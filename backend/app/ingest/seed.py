"""End-to-end seeder: terminology -> evidence (seed + PubMed + openFDA) -> Qdrant -> Neo4j -> eval questions.

Run:  python -m scripts.seed_all            (idempotent; re-running only adds what is missing)
"""

import json
import re
from collections import defaultdict

from sqlalchemy import func, select

from app.config import DATA_DIR
from app.db import neo4j_store, qdrant_store
from app.db.models import (
    Entity,
    EntitySynonym,
    EvalQuestion,
    EvidenceItem,
    Passage,
    SafetySignal,
    Source,
)
from app.db.postgres import init_schema, session_scope
from app.ingest.chunking import split_sentences, truncate_words, word_count
from app.ingest.indexer import index_pending
from app.services import openfda, pubmed

KNOWLEDGE = DATA_DIR / "seed" / "knowledge.json"
TRIAL_FILTER = (
    " AND (randomized controlled trial[pt] OR meta-analysis[pt] OR systematic review[pt] OR clinical trial[pt])"
    " AND english[la] AND hasabstract"
)
SAFETY_FILTER = " AND english[la] AND hasabstract"
CONFIDENCE = {"meta_analysis": 0.9, "systematic_review": 0.85, "rct": 0.8, "case_report": 0.5, "preclinical": 0.4,
              "unclassified": 0.35}  # by evidence level; anything else 0.6


def slug(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "-", s.upper()).strip("-")[:24]


def treatment_terms(t: dict) -> list[str]:
    return [x for x in (t["name"], t.get("latin"), t.get("sanskrit"), *t.get("synonyms", [])) if x]


def benefit_sentence(rec: dict, terms) -> str:
    """The abstract's statement about *this* treatment: prefer conclusion sentences that name it.

    A query like "Withania somnifera AND anxiety" also returns broad reviews whose conclusion is about other
    therapies; taking the conclusion blindly would attribute those findings to the herb.
    """
    secs = rec["abstract_sections"]
    conclusion = [x["text"] for x in secs if x["label"].startswith("CONCLUSION")] or [secs[-1]["text"]]
    if not terms:
        return " ".join(conclusion)
    pat = re.compile("|".join(re.escape(t) for t in terms), re.I)
    ordered = conclusion + [x["text"] for x in secs if x["label"].startswith("RESULT")] + [x["text"] for x in secs]
    for block in ordered:
        hits = [snt for snt in split_sentences(block) if pat.search(snt)]
        if hits:
            return " ".join(hits[:2])
    return " ".join(conclusion)


def studied_for_rows(s) -> list[dict]:
    """STUDIED_FOR edges weighted by how much clinical/review evidence we actually hold (preclinical/unclassified excluded)."""
    studied = s.execute(
        select(EvidenceItem.treatment_entity_id, EvidenceItem.condition_entity_id, func.count())
        .where(EvidenceItem.system == "ayurveda", EvidenceItem.evidence_type.in_(["modern_clinical_evidence", "review_evidence"]),
               EvidenceItem.evidence_level.not_in(["preclinical", "unclassified"]), EvidenceItem.condition_entity_id.is_not(None),
               EvidenceItem.treatment_entity_id.is_not(None))
        .group_by(EvidenceItem.treatment_entity_id, EvidenceItem.condition_entity_id)
    ).all()
    return [{"src": tid, "dst": cid, "props": {"evidence_count": n}} for tid, cid, n in studied]


class Seeder:
    def __init__(self, log=print, pubmed_per_query: int = 3):
        self.log = log
        self.k = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
        self.per_query = pubmed_per_query
        self.ids: dict[tuple[str, str], int] = {}  # (entity_type, name) -> entity id

    # ---------- entities ----------
    def _entity(self, s, etype, name, *, system=None, latin=None, sanskrit=None, synonyms=(), attributes=None) -> int:
        key = (etype, name)
        if key in self.ids:
            return self.ids[key]
        e = s.scalar(select(Entity).where(Entity.entity_type == etype, Entity.canonical_name == name))
        if not e:
            e = Entity(entity_type=etype, canonical_name=name, system=system, latin_name=latin,
                       sanskrit_name=sanskrit, attributes=attributes or {})
            s.add(e)
            s.flush()
        existing = {x.synonym.lower() for x in e.synonyms}
        for syn in synonyms:
            if syn and syn.lower() not in existing and syn.lower() != name.lower():
                s.add(EntitySynonym(entity_id=e.id, synonym=syn, language="en"))
                existing.add(syn.lower())
        self.ids[key] = e.id
        return e.id

    def seed_entities(self):
        k = self.k
        with session_scope() as s:
            for c in k["conditions"]:
                self._entity(s, "condition", c["name"], synonyms=c["synonyms"])
            for d in k["doshas"]:
                self._entity(s, "dosha", d, system="ayurveda")
            for p in k["plants"]:
                self._entity(s, "plant", p["name"], system="ayurveda", latin=p["latin"], sanskrit=p["sanskrit"],
                             synonyms=p["synonyms"], attributes={"part_used": p.get("part_used")})
                for chem in p["constituents"]:
                    self._entity(s, "phytochemical", chem)
            for f in k["formulations"]:
                self._entity(s, "formulation", f["name"], system="ayurveda", sanskrit=f["sanskrit"], synonyms=f["synonyms"])
            for d in k["drugs"]:
                self._entity(s, "drug", d["name"], system="modern", synonyms=[d["name"].lower(), *d.get("synonyms", [])])
            for item in k["plants"] + k["formulations"]:
                for sf in item.get("safety", []):
                    self._entity(s, "adverse_effect", sf["event"])
        self.log(f"entities: {len(self.ids)}")

    def _treatments(self):
        for p in self.k["plants"]:
            yield "plant", p
        for f in self.k["formulations"]:
            yield "formulation", f

    # ---------- seed traditional claims ----------
    def seed_traditional(self):
        n = 0
        with session_scope() as s:
            for etype, t in self._treatments():
                ext = f"seed-trad:{t['name']}"
                if s.scalar(select(Source.id).where(Source.external_id == ext)):
                    continue
                trad = t["traditional"]
                uses = trad["uses"]
                latin = f" ({t['latin']}, {t.get('part_used', '')})" if t.get("latin") else ""
                text = (
                    f"{t['sanskrit']}{latin} — seed summary of the traditional Ayurvedic description. "
                    f"Classical category: {trad['category']}. "
                    + (f"Traditional indications: {', '.join(uses)} (classical terms: {trad['classical_terms']}). " if uses else
                       f"Classical terms: {trad['classical_terms']}. ")
                    + (f"Described as pacifying {', '.join(t['pacifies'])} dosha. " if t.get("pacifies") else "")
                    + (f"Composed of {', '.join(t['contains'])}. " if t.get("contains") else "")
                    + "This is a traditional claim and is not by itself clinical evidence of efficacy."
                )
                src = Source(
                    source_type="pharmacopoeia", system="ayurveda", external_id=ext,
                    title=f"Ayurvedic Pharmacopoeia of India / classical texts — {t['sanskrit']} (seed summary)",
                    curation_status="seed_unverified",
                    license_note="Authored seed summary for the prototype; verify against API Part I monograph and classical texts.",
                )
                s.add(src)
                s.flush()
                passage = Passage(source_id=src.id, section="Traditional description", text=text, token_count=word_count(text))
                s.add(passage)
                s.flush()
                tid = self.ids[(etype, t["name"])]
                for i, use in enumerate(uses or [None]):
                    s.add(EvidenceItem(
                        evidence_id=f"AYU-{slug(t['name'])}-{i + 1}",
                        treatment=t["name"], treatment_entity_id=tid, system="ayurveda",
                        intended_use=use, condition_entity_id=self.ids.get(("condition", use)) if use else None,
                        benefit=f"Traditionally described for {use} ({trad['category']})." if use else trad["category"],
                        evidence_type="traditional_claim", evidence_level="pharmacopoeia",
                        source_id=src.id, passage_id=passage.id,
                        citation=f"Ayurvedic Pharmacopoeia of India / classical texts — {t['sanskrit']} [seed summary, unverified]",
                        page_section="Monograph: therapeutic uses", confidence=0.4,
                    ))
                    n += 1
        self.log(f"traditional claims: +{n}")

    # ---------- PubMed ----------
    def _add_pubmed(self, s, rec, *, treatment, system, treatment_eid, condition=None, adverse_effect=None,
                    interaction=None, force_type=None, terms=()) -> str | None:
        if s.scalar(select(Source.id).where(Source.pmid == rec["pmid"])):
            return None
        etype, level = pubmed.classify(rec["publication_types"], rec.get("mesh"),
                                       rec["title"] + " " + " ".join(x["text"] for x in rec["abstract_sections"]),
                                       title=rec["title"])
        if force_type:
            etype = force_type
        src = Source(
            source_type="pubmed_article", system=system, title=rec["title"], authors=", ".join(rec["authors"][:6]),
            year=rec["year"], journal=rec["journal"], doi=rec["doi"], pmid=rec["pmid"],
            url=f"https://pubmed.ncbi.nlm.nih.gov/{rec['pmid']}/", publication_types=rec["publication_types"],
        )
        s.add(src)
        s.flush()
        abstract = " ".join(f"{sec['label']}: {sec['text']}" if sec["label"] != "ABSTRACT" else sec["text"]
                            for sec in rec["abstract_sections"])
        text = truncate_words(f"{rec['title']} {abstract}", 380)
        passage = Passage(source_id=src.id, section="Title + abstract", text=text, token_count=word_count(text))
        s.add(passage)
        s.flush()
        ev_id = f"PM-{rec['pmid']}"
        s.add(EvidenceItem(
            evidence_id=ev_id, treatment=treatment, treatment_entity_id=treatment_eid, system=system,
            intended_use=condition, condition_entity_id=self.ids.get(("condition", condition)) if condition else None,
            benefit=None if (adverse_effect or interaction) else truncate_words(benefit_sentence(rec, terms), 80),
            adverse_effect=adverse_effect, interaction=interaction,
            evidence_type=etype, evidence_level=level, source_id=src.id, passage_id=passage.id,
            citation=pubmed.citation(rec), page_section="Abstract",
            confidence=CONFIDENCE.get(level, 0.6),
        ))
        return ev_id

    def seed_pubmed(self):
        added = 0
        jobs = []  # (query, kwargs, filter, force_type, safety_meta)
        for etype, t in self._treatments():
            tid = self.ids[(etype, t["name"])]
            for cond, q in t.get("studied_for", {}).items():
                jobs.append((q + TRIAL_FILTER, dict(treatment=t["name"], system="ayurveda", treatment_eid=tid, condition=cond,
                                                    terms=treatment_terms(t)), None, None))
            for sf in t.get("safety", []):
                jobs.append((sf["query"] + SAFETY_FILTER, dict(treatment=t["name"], system="ayurveda", treatment_eid=tid,
                             adverse_effect=sf["event"]), "pharmacovigilance", ("adverse", tid, sf)))
            for ix in t.get("interactions", []):
                if ix.get("query"):
                    jobs.append((ix["query"] + SAFETY_FILTER, dict(treatment=t["name"], system="ayurveda", treatment_eid=tid,
                                 interaction=f"{t['name']} + {ix['drug']}: {ix['effect']}"), "pharmacovigilance", ("interaction", tid, ix)))
        for d in self.k["drugs"]:
            if d.get("review_query"):
                did = self.ids[("drug", d["name"])]
                for cond in d["indicated_for"][:1]:
                    jobs.append((d["review_query"] + " AND english[la] AND hasabstract",
                                 dict(treatment=d["name"], system="modern", treatment_eid=did, condition=cond), None, None))

        for query, kw, force_type, safety in jobs:
            try:
                recs = pubmed.fetch(pubmed.search(query, retmax=self.per_query))
            except Exception as e:  # network hiccups should not abort the whole seed
                self.log(f"  ! PubMed failed for {query[:60]}…: {e}")
                continue
            with session_scope() as s:
                for rec in recs:
                    ev_id = self._add_pubmed(s, rec, force_type=force_type, **kw)
                    if not ev_id:
                        continue
                    added += 1
                    if safety:
                        kind, tid, meta = safety
                        if kind == "adverse":
                            s.add(SafetySignal(entity_id=tid, signal_type=meta["type"], event=meta["event"],
                                               evidence_id=ev_id, details={"pmid": rec["pmid"]}))
                        else:
                            s.add(SafetySignal(entity_id=tid, signal_type="interaction", event=meta["effect"],
                                               other_entity_id=self.ids[("drug", meta["drug"])], evidence_id=ev_id,
                                               details={"pmid": rec["pmid"]}))
            self.log(f"  PubMed {kw['treatment']:<12} {(kw.get('condition') or kw.get('adverse_effect') or 'interaction')[:32]:<32} +{len(recs)}")
        self.log(f"pubmed evidence: +{added}")

    def seed_guidance(self):
        """MedlinePlus patient guidance for every condition (real NLM health-topic summaries)."""
        from app.ingest.guidance import fetch_for_condition

        n = 0
        for c in self.k["conditions"]:
            try:
                ev = fetch_for_condition(self.ids[("condition", c["name"])], c["name"], c.get("medlineplus_term"))
                n += bool(ev)
                self.log(f"  MedlinePlus {c['name']:<28} {'ok' if ev else 'no topic'}")
            except Exception as e:
                self.log(f"  ! MedlinePlus failed for {c['name']}: {e}")
        self.log(f"guidance: {n} conditions")

    def seed_knowledge_interactions(self):
        """Every curated interaction becomes a safety signal, even when PubMed returned no article for it."""
        n = 0
        with session_scope() as s:
            for etype, t in self._treatments():
                tid = self.ids[(etype, t["name"])]
                for ix in t.get("interactions", []):
                    did = self.ids[("drug", ix["drug"])]
                    exists = s.scalar(select(SafetySignal.id).where(
                        SafetySignal.entity_id == tid, SafetySignal.other_entity_id == did, SafetySignal.signal_type == "interaction"))
                    if not exists:
                        s.add(SafetySignal(entity_id=tid, signal_type="interaction", event=ix["effect"], other_entity_id=did,
                                           details={"source": "seed_knowledge", "curation": "seed_unverified"}))
                        n += 1
        self.log(f"knowledge interactions: +{n}")

    # ---------- openFDA ----------
    SECTION_MAP = {
        "indications_and_usage": ("IND", "benefit"),
        "boxed_warning": ("BOX", "adverse_effect"),
        "contraindications": ("CI", "contraindication"),
        "adverse_reactions": ("ADR", "adverse_effect"),
        "drug_interactions": ("DDI", "interaction"),
        "warnings_and_cautions": ("WARN", "adverse_effect"),
    }

    def seed_openfda(self):
        added = 0
        for d in self.k["drugs"]:
            did = self.ids[("drug", d["name"])]
            with session_scope() as s:
                if s.scalar(select(func.count()).select_from(EvidenceItem).where(EvidenceItem.evidence_id.like(f"FDA-{slug(d['name'])}-%"))):
                    continue
            try:
                label = openfda.drug_label(d["name"].lower())
                faers = openfda.faers_top_reactions(d["name"].lower())
            except Exception as e:
                self.log(f"  ! openFDA failed for {d['name']}: {e}")
                continue
            with session_scope() as s:
                if label:
                    added += self._add_label(s, d, did, label)
                if faers:
                    added += self._add_reports(s, "faers", d["name"], did, "modern", faers, d["indicated_for"])
            self.log(f"  openFDA {d['name']:<14} label={'yes' if label else 'no'} faers={len(faers)}")
        for etype, t in self._treatments():
            term = t.get("caers_term")
            if not term:
                continue
            with session_scope() as s:
                if s.scalar(select(Source.id).where(Source.external_id == f"caers:{t['name']}")):
                    continue
            try:
                caers = openfda.caers_top_reactions(term)
            except Exception as e:
                self.log(f"  ! CAERS failed for {term}: {e}")
                continue
            if caers:
                with session_scope() as s:
                    added += self._add_reports(s, "caers", t["name"], self.ids[(etype, t["name"])], "ayurveda", caers, [])
            self.log(f"  CAERS  {t['name']:<14} reactions={len(caers)}")
        self.log(f"openFDA evidence: +{added}")

    def _add_label(self, s, d, did, label) -> int:
        src = Source(
            source_type="fda_label", system="modern", external_id=f"fda-label:{label['set_id']}",
            title=f"FDA drug label — {label['generic_name']}" + (f" ({label['brand_name']})" if label.get("brand_name") else ""),
            authors=label.get("manufacturer"), year=int(label["effective_time"][:4]) if label.get("effective_time") else None,
            url=label["url"],
        )
        s.add(src)
        s.flush()
        n = 0
        for section, (code, field) in self.SECTION_MAP.items():
            body = label["sections"].get(section)
            if not body:
                continue
            text = truncate_words(body, 300)
            passage = Passage(source_id=src.id, section=section.replace("_", " ").title(), text=text, token_count=word_count(text))
            s.add(passage)
            s.flush()
            cond = d["indicated_for"][0] if (code == "IND" and d["indicated_for"]) else None
            s.add(EvidenceItem(
                evidence_id=f"FDA-{slug(d['name'])}-{code}", treatment=d["name"], treatment_entity_id=did, system="modern",
                intended_use=cond, condition_entity_id=self.ids.get(("condition", cond)) if cond else None,
                **{field: truncate_words(body, 60)},
                evidence_type="regulatory_label", evidence_level="regulatory_label", source_id=src.id, passage_id=passage.id,
                citation=f"U.S. FDA label, {src.title}. openFDA set_id {label['set_id']}",
                page_section=section.replace("_", " ").title(), confidence=0.85,
            ))
            n += 1
        return n

    def _add_reports(self, s, db, name, eid, system, reactions, conditions) -> int:
        label = "FAERS (drug adverse event reports)" if db == "faers" else "CAERS (food & dietary-supplement adverse event reports)"
        src = Source(source_type=db, system=system, external_id=f"{db}:{name}",
                     title=f"openFDA {label} — {name}", url="https://open.fda.gov/")
        s.add(src)
        s.flush()
        listing = "; ".join(f"{r['event']} (n={r['count']})" for r in reactions)
        text = (f"openFDA {label} for {name}. Most frequently reported reactions: {listing}. "
                "Counts are spontaneous reports and do not establish causation or incidence.")
        passage = Passage(source_id=src.id, section="Top reported reactions", text=text, token_count=word_count(text))
        s.add(passage)
        s.flush()
        ev_id = f"PV-{db.upper()}-{slug(name)}"
        s.add(EvidenceItem(
            evidence_id=ev_id, treatment=name, treatment_entity_id=eid, system=system,
            adverse_effect=", ".join(r["event"] for r in reactions[:6]),
            evidence_type="pharmacovigilance", evidence_level="spontaneous_reports", source_id=src.id, passage_id=passage.id,
            citation=f"openFDA {db.upper()} query for {name} (accessed via api.fda.gov)", page_section="count by reaction",
            confidence=0.5,
        ))
        s.flush()
        for r in reactions:
            ae_id = self._entity(s, "adverse_effect", r["event"])
            s.add(SafetySignal(entity_id=eid, signal_type="adverse_event", event=r["event"], report_count=r["count"],
                               evidence_id=ev_id, source_id=src.id, details={"database": db, "ae_entity_id": ae_id}))
        return 1

    # ---------- Neo4j ----------
    def build_graph(self):
        neo4j_store.ensure_constraints()
        with session_scope() as s:
            ents = s.scalars(select(Entity)).all()
            neo4j_store.upsert_entities([
                {"eid": e.id, "entity_type": e.entity_type, "name": e.canonical_name, "latin_name": e.latin_name,
                 "sanskrit_name": e.sanskrit_name, "system": e.system} for e in ents
            ])
            name_to_id = {(e.entity_type, e.canonical_name): e.id for e in ents}
            rels = defaultdict(list)
            for etype, t in self._treatments():
                tid = name_to_id[(etype, t["name"])]
                for chem in t.get("constituents", []):
                    rels["HAS_CONSTITUENT"].append({"src": tid, "dst": name_to_id[("phytochemical", chem)], "props": {}})
                for part in t.get("contains", []):
                    rels["CONTAINS"].append({"src": tid, "dst": name_to_id[("plant", part)], "props": {}})
                for use in t["traditional"]["uses"]:
                    rels["TRADITIONALLY_USED_FOR"].append({"src": tid, "dst": name_to_id[("condition", use)], "props": {"curation": "seed_unverified"}})
                for d in t.get("pacifies", []):
                    rels["PACIFIES"].append({"src": tid, "dst": name_to_id[("dosha", d)], "props": {}})
                for ix in t.get("interactions", []):
                    rels["INTERACTS_WITH"].append({"src": tid, "dst": name_to_id[("drug", ix["drug"])], "props": {"effect": ix["effect"]}})
            for d in self.k["drugs"]:
                for cond in d["indicated_for"]:
                    rels["INDICATED_FOR"].append({"src": name_to_id[("drug", d["name"])], "dst": name_to_id[("condition", cond)], "props": {}})
            rels["STUDIED_FOR"] = studied_for_rows(s)
            for sig in s.scalars(select(SafetySignal).where(SafetySignal.signal_type.in_(["adverse_event", "contamination"]))):
                ae = name_to_id.get(("adverse_effect", sig.event))
                if ae:
                    db = (sig.details or {}).get("database", "literature")
                    props = ({"sider": True, "sider_frequency": ", ".join(sig.details.get("frequency") or [])} if db == "sider"
                             else {"reports": sig.report_count or 0, "database": db})
                    rels["HAS_ADVERSE_EVENT"].append({"src": sig.entity_id, "dst": ae, "props": props})
            for rel, rows in rels.items():
                neo4j_store.upsert_relations(rel, rows)
        self.log("graph: " + json.dumps(neo4j_store.stats()))

    # ---------- evaluation questions (auto-draft gold labels) ----------
    def seed_eval_questions(self):
        n = 0
        with session_scope() as s:
            ev = s.scalars(select(EvidenceItem)).all()
            by_treat_cond = defaultdict(list)
            by_treat_safety = defaultdict(list)
            for e in ev:
                if e.condition_entity_id:
                    by_treat_cond[(e.treatment_entity_id, e.condition_entity_id)].append(e)
                if e.adverse_effect or e.interaction or e.contraindication or e.evidence_type == "pharmacovigilance":
                    by_treat_safety[e.treatment_entity_id].append(e)
            drugs_for = defaultdict(list)
            for d in self.k["drugs"]:
                for c in d["indicated_for"]:
                    drugs_for[c].append(d["name"])

            def add(q, qtype, treat, conds, gold, facts, aes):
                nonlocal n
                if s.scalar(select(EvalQuestion.id).where(EvalQuestion.question == q)):
                    return
                s.add(EvalQuestion(question=q, query_type=qtype, treatment_terms=treat, condition_terms=conds,
                                   gold_evidence_ids=sorted(set(gold)), gold_facts=facts, gold_adverse_effects=sorted(set(aes))))
                n += 1

            # symptom-style questions ("I have X, what should I do?")
            for c in self.k["conditions"]:
                cid = self.ids[("condition", c["name"])]
                items = [e for e in ev if e.condition_entity_id == cid and
                         e.evidence_type in ("clinical_guidance", "traditional_claim", "regulatory_label")]
                if any(e.evidence_type == "clinical_guidance" for e in items) and len(items) >= 2:
                    facts = [e.benefit for e in items if e.evidence_type == "clinical_guidance" and e.benefit]
                    facts += [f"{e.treatment} is traditionally described for {c['name'].lower()}" for e in items if e.evidence_type == "traditional_claim"][:2]
                    add(f"I have {c['name'].lower()}, what should I do?", "symptom", [], [c["name"]],
                        [e.evidence_id for e in items], facts, [])

            for etype, t in self._treatments():
                tid = self.ids[(etype, t["name"])]
                for cond in t.get("studied_for", {}):
                    cid = self.ids[("condition", cond)]
                    ay = by_treat_cond.get((tid, cid), [])
                    clinical = [e for e in ay if e.evidence_type != "traditional_claim"]
                    if not clinical:
                        continue
                    comps = drugs_for.get(cond, [])
                    mod = [e for d in comps for e in by_treat_cond.get((self.ids[("drug", d)], cid), [])]
                    facts = [f"{e.treatment}: {e.benefit}" for e in (ay + mod)[:4] if e.benefit]
                    add(f"How does {t['name']} ({t.get('latin', t['sanskrit'])}) compare with modern treatment for {cond.lower()}?",
                        "comparative", [t["name"], *comps], [cond], [e.evidence_id for e in ay + mod], facts, [])
                safety = by_treat_safety.get(tid, [])
                if safety:
                    aes = [x.event for x in s.scalars(select(SafetySignal).where(SafetySignal.entity_id == tid))][:8]
                    add(f"What are the known safety concerns and adverse effects of {t['name']}?", "safety", [t["name"]], [],
                        [e.evidence_id for e in safety], [f"{t['name']} adverse effect: {a}" for a in aes[:4]], aes)
        self.log(f"eval questions: +{n} (auto_draft — review gold labels in the Evaluation page)")

    def run(self, skip_remote: bool = False):
        init_schema()
        qdrant_store.ensure_collection()
        self.seed_entities()
        self.seed_traditional()
        if not skip_remote:
            self.seed_pubmed()
            self.seed_openfda()
            self.seed_guidance()
        self.seed_knowledge_interactions()
        n = index_pending(self.log)
        self.log(f"indexed passages: {n} (Qdrant total {qdrant_store.count()})")
        self.build_graph()
        self.seed_eval_questions()
        from app.analysis.prakriti import ensure_demo_dataset

        ensure_demo_dataset(self.log)
