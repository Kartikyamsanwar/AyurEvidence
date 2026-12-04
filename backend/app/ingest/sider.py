"""SIDER 4.1 — side effects of marketed drugs, text-mined from public drug labels (http://sideeffects.embl.de/).

For every drug entity we hold (matched by name / synonym to SIDER's drug_names.tsv) this adds
  * one Source + Passage + EvidenceItem `SIDER-<DRUG>` (regulatory_label: SIDER is extracted from package inserts),
  * one SafetySignal per MedDRA preferred term (frequency from meddra_freq.tsv where the label states one),
  * Neo4j (Drug)-[:HAS_ADVERSE_EVENT {sider: true}]->(AdverseEffect).

Licence: CC BY-SA 4.0 (stated on http://sideeffects.embl.de/about/). Attribution + share-alike: any redistributed
derivative of these rows must carry the same licence.
"""

import re
from collections import Counter, defaultdict

from sqlalchemy import func, select

from app.db import neo4j_store
from app.db.models import Entity, EntitySynonym, EvidenceItem, Passage, SafetySignal, Source
from app.db.postgres import init_schema, session_scope
from app.ingest.chunking import truncate_words, word_count
from app.ingest.datasets import download, raw_dir, read_tsv, record_import

BASE = "http://sideeffects.embl.de/media/download/"
FILES = {"names": "drug_names.tsv", "se": "meddra_all_se.tsv.gz", "freq": "meddra_freq.tsv.gz"}
SE_COLS = ["stitch_flat", "stitch_stereo", "umls_label", "meddra_type", "umls_meddra", "side_effect"]
FREQ_COLS = ["stitch_flat", "stitch_stereo", "umls_label", "placebo", "frequency", "lower", "upper",
             "meddra_type", "umls_meddra", "side_effect"]
LICENCE = "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"
CITATION = ("Kuhn M, Letunic I, Jensen LJ, Bork P. The SIDER database of drugs and side effects. "
            "Nucleic Acids Res. 2016;44(D1):D1075-D1079. doi:10.1093/nar/gkv1075")
# our canonical name -> SIDER's name, where SIDER files the drug under its parent compound
ALIASES = {"levothyroxine": "thyroxine"}


def slug(s: str) -> str:
    return re.sub(r"[^A-Z0-9]+", "-", s.upper()).strip("-")[:24]


# ---------------- parsers (pure; unit-tested) ----------------
def parse_drug_names(rows) -> dict[str, set[str]]:
    """lower drug name -> SIDER flat compound ids (CID1…); a name can map to several ids."""
    out: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r.get("cid") and r.get("name"):
            out[r["name"].lower()].add(r["cid"])
    return out


def parse_side_effects(rows, cids: set[str]) -> dict[str, dict[str, dict]]:
    """compound id -> {UMLS CUI (MedDRA PT) -> {"name", "cui"}} for the requested compounds; LLT rows are dropped."""
    out: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r["stitch_flat"] in cids and r["meddra_type"] == "PT":
            out[r["stitch_flat"]].setdefault(r["umls_meddra"], {"name": r["side_effect"], "cui": r["umls_meddra"]})
    return out


def parse_frequencies(rows, cids: set[str]) -> dict[tuple[str, str], dict]:
    """(compound id, CUI) -> {"labels": sorted descriptions, "upper": max upper bound}; placebo-arm rows excluded."""
    out: dict[tuple[str, str], dict] = {}
    for r in rows:
        if r["stitch_flat"] not in cids or r["meddra_type"] != "PT" or r["placebo"] == "placebo":
            continue
        cur = out.setdefault((r["stitch_flat"], r["umls_meddra"]), {"labels": set(), "upper": None})
        cur["labels"].add(r["frequency"])
        try:
            up = float(r["upper"])
            cur["upper"] = up if cur["upper"] is None else max(cur["upper"], up)
        except ValueError:
            pass
    return {k: {"labels": sorted(v["labels"]), "upper": v["upper"]} for k, v in out.items()}


def sider_page(cid: str) -> str:
    return f"http://sideeffects.embl.de/drugs/{int(cid.removeprefix('CID1'))}/"


def describe(drug: str, effects: list[dict]) -> str:
    with_freq = [e for e in effects if e.get("upper") is not None]
    with_freq.sort(key=lambda e: -e["upper"])
    rest = sorted(e["name"] for e in effects if e.get("upper") is None)
    parts = [f"SIDER 4.1 lists {len(effects)} side effects (MedDRA preferred terms) for {drug}, extracted from public "
             "drug labels."]
    if with_freq:
        parts.append("With a label-stated frequency: " + "; ".join(
            f"{e['name']} ({', '.join(e['labels'])})" for e in with_freq) + ".")
    if rest:
        parts.append("Without a stated frequency: " + ", ".join(rest) + ".")
    parts.append("Label listings do not establish causation; frequencies come from clinical-trial sections of labels.")
    return " ".join(parts)


# ---------------- import ----------------
def import_sider(log=print, *, force: bool = False, graph: bool = True) -> dict:
    init_schema()
    d = raw_dir("sider")
    paths = {k: download(BASE + f, d / f, log) for k, f in FILES.items()}
    names = parse_drug_names(read_tsv(paths["names"], header=False, fieldnames=["cid", "name"]))

    with session_scope() as s:
        drugs = s.scalars(select(Entity).where(Entity.entity_type == "drug")).all()
        syns = defaultdict(list)
        for eid, syn in s.execute(select(EntitySynonym.entity_id, EntitySynonym.synonym)
                                  .where(EntitySynonym.entity_id.in_([x.id for x in drugs]))):
            syns[eid].append(syn)
        targets = {}
        for e in drugs:
            cands = [e.canonical_name.lower(), *(x.lower() for x in syns[e.id])]
            cands += [ALIASES[c] for c in cands if c in ALIASES]
            cids = set().union(*(names.get(c, set()) for c in cands))
            if cids:
                targets[e.id] = (e.canonical_name, cids)
            else:
                log(f"  SIDER: no compound for {e.canonical_name}")
    all_cids = set().union(*(c for _, c in targets.values())) if targets else set()
    se = parse_side_effects(read_tsv(paths["se"], header=False, fieldnames=SE_COLS), all_cids)
    freq = parse_frequencies(read_tsv(paths["freq"], header=False, fieldnames=FREQ_COLS), all_cids)

    counts = Counter()
    edges = []
    with session_scope() as s:
        ae_by_name = {e.canonical_name.lower(): e for e in s.scalars(select(Entity).where(Entity.entity_type == "adverse_effect"))}
        for did, (dname, cids) in sorted(targets.items(), key=lambda x: x[1][0]):
            ext = f"sider:{dname}"
            old = s.scalar(select(Source).where(Source.external_id == ext))
            if old and not force:
                counts["drugs_skipped_existing"] += 1
                continue
            if old:
                s.delete(old)  # cascades to passage, evidence item and signals
                s.flush()
            merged: dict[str, dict] = {}
            for cid in sorted(cids):
                for cui, eff in se.get(cid, {}).items():
                    f = freq.get((cid, cui))
                    cur = merged.setdefault(cui, {**eff, "labels": [], "upper": None})
                    if f:
                        cur["labels"] = sorted(set(cur["labels"]) | set(f["labels"]))
                        ups = [x for x in (cur["upper"], f["upper"]) if x is not None]
                        cur["upper"] = max(ups) if ups else None
            if not merged:
                continue
            effects = list(merged.values())
            main_cid = sorted(cids)[0]
            src = Source(source_type="sider", system="modern", external_id=ext, title=f"SIDER 4.1 side effects — {dname}",
                         year=2015, url=sider_page(main_cid), license_note=f"SIDER 4.1, {LICENCE}")
            s.add(src)
            s.flush()
            text = truncate_words(describe(dname, effects), 380)
            passage = Passage(source_id=src.id, section="Side effects (MedDRA PT)", text=text, token_count=word_count(text))
            s.add(passage)
            s.flush()
            top = sorted(effects, key=lambda e: -(e["upper"] or 0))[:8]
            ev_id = f"SIDER-{slug(dname)}"
            s.add(EvidenceItem(
                evidence_id=ev_id, treatment=dname, treatment_entity_id=did, system="modern",
                adverse_effect=", ".join(e["name"] for e in top), evidence_type="regulatory_label",
                evidence_level="regulatory_label", source_id=src.id, passage_id=passage.id,
                citation=f"SIDER 4.1, {dname} ({', '.join(sorted(cids))}). {CITATION}", page_section="meddra_all_se / meddra_freq",
                confidence=0.75,
            ))
            s.flush()
            for e in effects:
                ae = ae_by_name.get(e["name"].lower())
                if ae is None:
                    ae = Entity(entity_type="adverse_effect", canonical_name=e["name"][:200], attributes={"umls_cui": e["cui"]})
                    s.add(ae)
                    s.flush()
                    ae_by_name[e["name"].lower()] = ae
                    counts["adverse_effect_entities_new"] += 1
                s.add(SafetySignal(entity_id=did, signal_type="adverse_event", event=ae.canonical_name, evidence_id=ev_id,
                                   source_id=src.id, details={"database": "sider", "umls_cui": e["cui"], "meddra_type": "PT",
                                                              "frequency": e["labels"], "frequency_upper": e["upper"],
                                                              "ae_entity_id": ae.id}))
                edges.append({"src": did, "dst": ae.id, "props": {"sider": True, "sider_frequency": ", ".join(e["labels"])}})
                counts["safety_signals"] += 1
            counts["drugs_imported"] += 1
            log(f"  SIDER {dname:<16} {len(effects)} side effects ({sum(e['upper'] is not None for e in effects)} with frequency)")
        new_ae = [{"eid": e.id, "entity_type": "adverse_effect", "name": e.canonical_name, "latin_name": None,
                   "sanskrit_name": None, "system": None} for e in ae_by_name.values()]
    if graph and edges:
        neo4j_store.ensure_constraints()
        neo4j_store.upsert_entities(new_ae)
        neo4j_store.upsert_relations("HAS_ADVERSE_EVENT", edges)
    counts["drugs_matched"] = len(targets)
    with session_scope() as s:  # totals in the database, so a resumed run still reports the full import
        totals = {
            "drugs": s.scalar(select(func.count()).select_from(Source).where(Source.source_type == "sider")),
            "safety_signals": s.scalar(select(func.count()).select_from(SafetySignal)
                                       .where(SafetySignal.details["database"].astext == "sider")),
            "evidence_items": s.scalar(select(func.count()).select_from(EvidenceItem).where(EvidenceItem.evidence_id.like("SIDER-%"))),
        }
    record_import("sider-4.1", name="SIDER 4.1 (Side Effect Resource)", version="4.1 (2015-10-21)",
                  url="http://sideeffects.embl.de/", licence=LICENCE, citation=CITATION, counts=totals,
                  notes="Restricted to drugs held in the terminology; MedDRA preferred terms only")
    return {**dict(counts), **{f"total_{k}": v for k, v in totals.items()}}
