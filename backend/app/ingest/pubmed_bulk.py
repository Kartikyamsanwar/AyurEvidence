"""Bulk PubMed import: pages through NCBI E-utilities and stores each abstract as a `PM-<pmid>` evidence item.

* esearch (usehistory=y, newest first; split by publication year above PubMed's 10k-id ceiling) -> PMIDs
* PMIDs already in `sources.pmid` are skipped before fetching, so an interrupted run resumes where it stopped
* efetch in POSTed batches of 200 (3 req/s without an API key, 10/s with NCBI_API_KEY)
* treatment / condition are mapped with the spaCy terminology (seed + IMPPAT plants); `Seeder._add_pubmed` and
  `benefit_sentence` write the row, exactly as the regular seeder does

Presets
  ayurveda    Ayurveda[tiab] OR Ayurvedic[tiab]                         (~7.4k). Treatment = plant / formulation named
              in the title (else abstract); otherwise "Ayurveda (unspecified)" with no treatment entity.
  herbs       one query per seed plant / formulation (Latin + common + Sanskrit names), treatment = that herb.
  herbal_rct  (herbal medicine[mh] OR plant extracts[mh]) AND randomized controlled trial[pt]   (~9.4k). Kept only
              when the trial's herb maps to a plant / formulation used in Ayurveda (seed or IMPPAT System_of_Medicine);
              other herbal trials are counted as skipped, never assigned to a herb they are not about.
"""

import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

from sqlalchemy import func, select

from app.db import neo4j_store, qdrant_store
from app.db.models import DatasetImport, Entity, EntitySynonym, EvidenceItem, Passage, Source
from app.db.postgres import init_schema, session_scope
from app.ingest.datasets import record_import
from app.ingest.seed import CONFIDENCE, Seeder, studied_for_rows
from app.services import pubmed
from app.services.terminology import terminology

FILTERS = " AND english[la] AND hasabstract"
EFETCH_BATCH = 200
UNSPECIFIED = "Ayurveda (unspecified)"
# corrections, retractions and opinion pieces are not evidence
SKIP_TYPES = {"retracted publication", "retraction of publication", "published erratum", "erratum", "comment",
              "editorial", "expression of concern"}
# synonyms too ambiguous for a free-text [tiab] search (a university, a common word, a gene symbol …)
AMBIGUOUS_TERMS = {"amrita", "bel", "bael", "arjun", "harad", "three fruits", "three pungents", "rasa shastra",
                   "ayurvedic metals", "satavar", "kutaj", "sunthi", "dry ginger"}
LICENCE = ("NLM/NCBI E-utilities terms (https://www.ncbi.nlm.nih.gov/home/about/policies/). Abstracts remain under "
           "their publishers' copyright; stored for non-commercial research retrieval with PMID citation.")


@dataclass
class Job:
    label: str
    query: str
    system: str = "ayurveda"
    treatment: str | None = None          # fixed treatment name (herb queries); None = map with terminology
    treatment_eid: int | None = None
    terms: list[str] = field(default_factory=list)
    require_ayurvedic: bool = False        # drop records whose herb is not an Ayurvedic plant / formulation
    fallback_unspecified: bool = False


def _tiab(term: str) -> str:
    term = term.replace('"', "")
    return f'"{term}"[tiab]'


def herb_query(names: list[str]) -> str:
    keep = [n for n in dict.fromkeys(names) if n and len(n) >= 4 and n.lower() not in AMBIGUOUS_TERMS]
    return "(" + " OR ".join(_tiab(n) for n in keep) + ")"


def herb_jobs() -> list[Job]:
    seeder = Seeder(log=lambda *_: None)
    with session_scope() as s:
        ids = {(e.entity_type, e.canonical_name): e.id for e in s.scalars(select(Entity).where(
            Entity.entity_type.in_(["plant", "formulation"])))}
    jobs = []
    for etype, t in seeder._treatments():
        names = [t["name"], t.get("latin"), t.get("sanskrit"), *t.get("synonyms", [])]
        jobs.append(Job(label=f"herb:{t['name']}", query=herb_query(names), treatment=t["name"],
                        treatment_eid=ids.get((etype, t["name"])), terms=[n for n in names if n]))
    return jobs


def preset_jobs(names: list[str]) -> list[Job]:
    jobs = []
    for n in names:
        if n == "ayurveda":
            jobs.append(Job("ayurveda", "(Ayurveda[tiab] OR Ayurvedic[tiab])", fallback_unspecified=True))
        elif n == "herbs":
            jobs += herb_jobs()
        elif n == "herbal_rct":
            jobs.append(Job("herbal_rct", "((herbal medicine[mh] OR plant extracts[mh]) AND randomized controlled trial[pt])",
                            require_ayurvedic=True))
        else:
            raise ValueError(f"unknown preset {n!r} (ayurveda | herbs | herbal_rct)")
    return jobs


def pick_mentions(mentions_title, mentions_abstract, types) -> object | None:
    """First mention of the given entity types, preferring the title."""
    return next((m for m in [*mentions_title, *mentions_abstract] if m.entity_type in types), None)


def is_excluded(rec: dict) -> bool:
    return bool({p.lower() for p in rec.get("publication_types", [])} & SKIP_TYPES)


class BulkImporter:
    def __init__(self, log=print):
        self.log = log
        self.seeder = Seeder(log=lambda *_: None)
        self.term = terminology()
        self.names: dict[int, list[str]] = {}
        self.rejected: set[str] = set()  # fetched this run but not stored (excluded type / no Ayurvedic herb)

    def _names_of(self, eid: int) -> list[str]:
        if eid not in self.names:
            with session_scope() as s:
                e = s.get(Entity, eid)
                syns = s.scalars(select(EntitySynonym.synonym).where(EntitySynonym.entity_id == eid)).all()
                self.names[eid] = [x for x in (e.canonical_name, e.latin_name, e.sanskrit_name, *syns) if x]
        return self.names[eid]

    def _map(self, job: Job, rec: dict):
        """-> (treatment, treatment_eid, condition_name, terms) or None to skip."""
        abstract = " ".join(x["text"] for x in rec["abstract_sections"])
        mt, ma = self.term.extract(rec["title"], literature=True), self.term.extract(abstract, literature=True)
        cond = pick_mentions(mt, ma, {"condition"})
        if cond:
            self.seeder.ids[("condition", cond.canonical_name)] = cond.entity_id
        if job.treatment:
            return job.treatment, job.treatment_eid, cond.canonical_name if cond else None, job.terms
        treat = pick_mentions(mt, ma, {"plant", "formulation"})
        if treat and (treat.system == "ayurveda" or not job.require_ayurvedic):
            return treat.canonical_name, treat.entity_id, cond.canonical_name if cond else None, self._names_of(treat.entity_id)
        if job.fallback_unspecified:
            return UNSPECIFIED, None, cond.canonical_name if cond else None, ["Ayurveda", "Ayurvedic"]
        return None

    def run_job(self, job: Job, *, cap_per_query: int | None, budget: int | None, existing: set[str]) -> dict:
        query = job.query + FILTERS
        available = pubmed.count(query)
        ids = pubmed.search_all(query, limit=cap_per_query)
        todo = [p for p in ids if p not in existing and p not in self.rejected]
        if budget is not None:
            todo = todo[:budget]
        self.log(f"  [{job.label}] available={available} retrieved={len(ids)} new={len(todo)}")
        c = Counter()
        t0 = time.perf_counter()
        for i in range(0, len(todo), EFETCH_BATCH):
            batch = todo[i : i + EFETCH_BATCH]
            try:
                recs = pubmed.fetch(batch)
            except Exception as e:  # keep going; the skipped ids are retried on the next run
                self.log(f"    ! efetch failed ({e}); {len(batch)} ids left for the next run")
                c["fetch_errors"] += len(batch)
                continue
            c["no_abstract"] += len(batch) - len(recs)
            with session_scope() as s:
                for rec in recs:
                    self.rejected.add(rec["pmid"])  # until stored below; not refetched by later queries this run
                    if is_excluded(rec):
                        c["excluded_type"] += 1
                        continue
                    mapped = self._map(job, rec)
                    if not mapped:
                        c["skipped_no_ayurvedic_herb"] += 1
                        continue
                    treatment, teid, cond, terms = mapped
                    if self.seeder._add_pubmed(s, rec, treatment=treatment, system=job.system, treatment_eid=teid,
                                               condition=cond, terms=terms):
                        existing.add(rec["pmid"])
                        self.rejected.discard(rec["pmid"])
                        c["added"] += 1
                        c["with_condition"] += bool(cond)
                        c["unspecified_treatment"] += treatment == UNSPECIFIED
            done = min(i + EFETCH_BATCH, len(todo))
            rate = done / max(time.perf_counter() - t0, 1e-6)
            self.log(f"    fetched {done}/{len(todo)} · added {c['added']} · {rate:.1f} records/s")
        in_corpus = sum(p in existing for p in ids)  # stored as evidence, not merely fetched
        return {"query": query, "available": available, "retrieved_ids": len(ids), "in_corpus": in_corpus, **c}

    def run(self, jobs: list[Job], *, cap: int | None = None, cap_per_query: int | None = None) -> dict:
        init_schema()
        self.term.ensure_current()
        with session_scope() as s:
            existing = set(s.scalars(select(Source.pmid).where(Source.pmid.is_not(None))))
            prev = s.get(DatasetImport, "pubmed-bulk")
            per_query = dict(prev.counts.get("queries", {})) if prev else {}
        self.log(f"PubMed bulk: {len(jobs)} queries, {len(existing)} PMIDs already in the corpus, cap={cap or 'none'}")
        added = 0
        for job in jobs:
            budget = None if cap is None else cap - added
            if budget is not None and budget <= 0:
                self.log(f"  cap of {cap} reached; stopping before {job.label}")
                break
            res = self.run_job(job, cap_per_query=cap_per_query, budget=budget, existing=existing)
            added += res.get("added", 0)
            per_query[job.label] = {**per_query.get(job.label, {}), **res,
                                    "added_last_run": res.get("added", 0)}
            with session_scope() as s:
                n_pm = s.scalar(select(func.count()).select_from(EvidenceItem).where(EvidenceItem.evidence_id.like("PM-%")))
            record_import("pubmed-bulk", name="PubMed abstracts (NCBI E-utilities bulk import)", version=time.strftime("%Y-%m-%d"),
                          url="https://pubmed.ncbi.nlm.nih.gov/", licence=LICENCE,
                          citation="NCBI PubMed; each evidence item cites its own PMID",
                          counts={"pubmed_evidence_total": n_pm, "added_last_run": added, "queries": per_query})
        return {"added": added, "queries": per_query}


def reclassify(log=print) -> Counter:
    """Re-derive evidence type/level of stored PubMed items from publication types + title/abstract (MeSH is not
    stored, so text cues decide). Run after changing the classification rules; items whose type was forced by the
    seeder (pharmacovigilance queries) are left alone."""
    changes = Counter()
    with session_scope() as s:
        rows = s.execute(
            select(EvidenceItem, Source, Passage.text).join(Source, EvidenceItem.source_id == Source.id)
            .join(Passage, EvidenceItem.passage_id == Passage.id)
            .where(EvidenceItem.evidence_id.like("PM-%"),
                   EvidenceItem.evidence_type.in_(["modern_clinical_evidence", "review_evidence"]))
        ).all()
        retyped: dict[str, list[str]] = defaultdict(list)  # new evidence_type -> embedded passage ids
        for ev, src, text in rows:
            etype, level = pubmed.classify(src.publication_types or [], None, text, title=src.title)
            if (etype, level) != (ev.evidence_type, ev.evidence_level):
                changes[f"{ev.evidence_level}->{level}"] += 1
                if etype != ev.evidence_type and ev.passage_id:
                    retyped[etype].append(ev.passage_id)
                ev.evidence_type, ev.evidence_level = etype, level
                ev.confidence = CONFIDENCE.get(level, 0.6)
        embedded = set(s.scalars(select(Passage.id).where(Passage.id.in_([p for ps in retyped.values() for p in ps]),
                                                           Passage.embedded.is_(True))))
    for etype, pids in retyped.items():  # keep the Qdrant payload filter in step with PostgreSQL
        if pids := [p for p in pids if p in embedded]:
            qdrant_store.client().set_payload(qdrant_store.collection(), payload={"evidence_type": etype}, points=pids)
    log(f"  reclassified {sum(changes.values())} of {len(rows)} PubMed items: {dict(changes.most_common())}")
    return changes


def update_studied_for(log=print) -> int:
    with session_scope() as s:
        rows = studied_for_rows(s)
    neo4j_store.run("MATCH ()-[r:STUDIED_FOR]->() DELETE r")  # edges whose evidence no longer qualifies go too
    neo4j_store.upsert_relations("STUDIED_FOR", rows)
    log(f"  Neo4j STUDIED_FOR edges refreshed: {len(rows)}")
    return len(rows)


def slug_label(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60]
