"""IMPPAT 2.0 — Indian Medicinal Plants, Phytochemistry And Therapeutics (https://cb.imsc.res.in/imppat/).

Imports plants, phytochemicals and therapeutic uses as terminology entities (PostgreSQL) and builds
  (Plant)-[:HAS_CONSTITUENT {parts}]->(Phytochemical)
  (Plant)-[:TRADITIONALLY_USED_FOR {imppat: true}]->(Condition | TherapeuticUse)
in Neo4j.

Licence: CC BY-NC-ND 4.0 (stated on https://cb.imsc.res.in/imppat/download). Non-commercial academic use with
attribution is allowed; the raw files stay in data/raw/imppat (not redistributed) and no modified copy of the
dataset is published.

Curation notes
* Plants already in the curated seed (e.g. Ashwagandha = Withania somnifera) are matched by Latin name or Latin
  synonym and enriched, not duplicated.
* `system = "ayurveda"` only for plants whose IMPPAT `System_of_Medicine` lists Ayurveda; other plants (Siddha, Unani,
  Sowa Rigpa, Homeopathy, or none recorded) keep `system = NULL` and their systems in `attributes.imppat.systems`.
* A therapeutic-use term that equals an existing condition (name or synonym) links to that condition; every other
  term (many are pharmacological categories such as "diuretics") becomes a `therapeutic_use` entity, not a condition.
* Common names shared by several plants (e.g. "Brahmi") or already used by another entity are not added as
  synonyms, so terminology matching stays unambiguous.
"""

from collections import Counter, defaultdict
from pathlib import Path

from sqlalchemy import func, select

from app.db import neo4j_store
from app.db.models import Entity, EntitySynonym
from app.db.postgres import init_schema, session_scope
from app.ingest.datasets import download, raw_dir, read_tsv, record_import

BASE = "https://cb.imsc.res.in/imppat/images/Batch_Download/"
FILES = {
    "plants": "Plant_Information_IMPPAT.tsv",
    "chemicals": "Chemical_Information_IMPPAT_Phytochemicals.tsv",
    "plant_chem": "IMPPAT_Phytochemical_Plant_Association.tsv",
    "plant_use": "IMPPAT_TherapeuticUse_Plant_Association.tsv",
}
LICENCE = "CC BY-NC-ND 4.0 (https://creativecommons.org/licenses/by-nc-nd/4.0/) — non-commercial use with attribution; no redistribution of modified data"
CITATION = ("Vivek-Ananth RP, Mohanraj K, Sahoo AK, Samal A. IMPPAT 2.0: an enhanced and expanded phytochemical atlas "
            "of Indian medicinal plants. ACS Omega 2023;8(9):8827-8845. doi:10.1021/acsomega.3c00156")
MAX_NAME = 200  # entities.canonical_name / entity_synonyms.synonym width


def _split(v: str, sep: str = "|") -> list[str]:
    return [x.strip() for x in (v or "").split(sep) if x.strip()]


# ---------------- parsers (pure; unit-tested) ----------------
def parse_plants(rows) -> list[dict]:
    out = []
    for r in rows:
        name = r.get("Indian_Medicinal_plant", "")
        if not name:
            continue
        syns = [s for s in _split(r.get("Synonymous names", "")) if s.lower() != name.lower()]
        out.append({
            "imppat_id": r["Plant_identifier"], "name": name, "synonyms": list(dict.fromkeys(syns)),
            "family": r.get("Family") or None, "common_name": r.get("Common_name") or None,
            "iucn": r.get("IUCN_Red_List_Category") or None,
            "systems": _split(r.get("System_of_Medicine", ""), ","),
        })
    return out


def parse_chemicals(rows) -> dict[str, dict]:
    out = {}
    for r in rows:
        cid = r.get("IMPPAT_Phytochemical_identifier")
        name = r.get("Phytochemical name_standardised")
        if not cid or not name:
            continue
        pubchem = r.get("Pubchem_CID", "")
        out[cid] = {"imppat_id": cid, "name": name,
                    "pubchem_cid": pubchem.removeprefix("CID_") or None, "inchikey": r.get("InChIKey") or None}
    return out


def parse_plant_chemicals(rows) -> dict[tuple[str, str], list[str]]:
    """(plant_id, phytochemical_id) -> sorted plant parts the constituent was reported in."""
    parts: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in rows:
        key = (r.get("Plant_identifier", ""), r.get("IMPPAT_Phytochemical_identifier", ""))
        if all(key):
            parts[key].update(_split(r.get("Plant_part", ""), ","))
    return {k: sorted(v) for k, v in parts.items()}


def parse_plant_uses(rows) -> dict[tuple[str, str], list[str]]:
    """(plant_id, therapeutic use term) -> plant parts (often empty)."""
    parts: dict[tuple[str, str], set[str]] = defaultdict(set)
    for r in rows:
        key = (r.get("IMPPAT_Plant_identifier", ""), (r.get("Therapeutic_use") or "").strip())
        if all(key):
            parts[key].update(_split(r.get("Plant_part", ""), ","))
    return {k: sorted(v) for k, v in parts.items()}


def merge_plant_attrs(a: dict, b: dict) -> dict:
    """Combine the IMPPAT attributes of two records that resolve to the same plant entity."""
    union = lambda k: sorted(set(a.get(k) or []) | set(b.get(k) or []))  # noqa: E731
    return {**a, "ids": union("ids"), "names": union("names"), "systems": union("systems"),
            "therapeutic_uses": union("therapeutic_uses"),
            "n_phytochemicals": (a.get("n_phytochemicals") or 0) + (b.get("n_phytochemicals") or 0)}


def display_name(term: str) -> str:
    return term[:1].upper() + term[1:]


def _fit(name: str) -> str:
    return name if len(name) <= MAX_NAME else name[: MAX_NAME - 1] + "…"


# ---------------- import ----------------
def fetch_files(log=print) -> dict[str, Path]:
    d = raw_dir("imppat")
    return {k: download(BASE + f, d / f, log) for k, f in FILES.items()}


def import_imppat(log=print, *, ayurveda_only: bool = False, graph: bool = True) -> dict:
    init_schema()
    paths = fetch_files(log)
    plants = parse_plants(read_tsv(paths["plants"]))
    if ayurveda_only:
        plants = [p for p in plants if "Ayurveda" in p["systems"]]
    plant_ids = {p["imppat_id"] for p in plants}
    chems = parse_chemicals(read_tsv(paths["chemicals"]))
    pc = {k: v for k, v in parse_plant_chemicals(read_tsv(paths["plant_chem"])).items() if k[0] in plant_ids and k[1] in chems}
    pu = {k: v for k, v in parse_plant_uses(read_tsv(paths["plant_use"])).items() if k[0] in plant_ids}
    log(f"  IMPPAT parsed: {len(plants)} plants, {len({c for _, c in pc})} phytochemicals, "
        f"{len({u for _, u in pu})} therapeutic uses, {len(pc)} plant-constituent and {len(pu)} plant-use pairs")

    counts = Counter()
    with session_scope() as s:
        ents = s.scalars(select(Entity)).all()
        by_key = {(e.entity_type, e.canonical_name.lower()): e for e in ents}
        taken = defaultdict(set)  # lower term -> entity ids that already own it (names + synonyms)
        for e in ents:
            for t in (e.canonical_name, e.latin_name, e.sanskrit_name):
                if t:
                    taken[t.lower()].add(e.id)
        for eid, syn in s.execute(select(EntitySynonym.entity_id, EntitySynonym.synonym)):
            taken[syn.lower()].add(eid)
        terms_of = defaultdict(set)  # entity id -> its lower-cased names and synonyms
        for t, ids in taken.items():
            for eid in ids:
                terms_of[eid].add(t)
        plant_by_latin, cond_by_term = {}, {}
        for e in ents:
            if e.entity_type == "plant":
                for t in terms_of[e.id]:
                    plant_by_latin.setdefault(t, e)
            elif e.entity_type == "condition":
                for t in terms_of[e.id]:
                    cond_by_term.setdefault(t, e)

        # --- plants ---
        n_chem = Counter(pid for pid, _c in pc)
        common_freq = Counter(p["common_name"].lower() for p in plants if p["common_name"])
        plant_entity: dict[str, Entity] = {}
        pending_syns: list[tuple[Entity, str, str]] = []
        uses_by_plant = defaultdict(list)
        for (pid, use), _parts in pu.items():
            uses_by_plant[pid].append(use)
        seen_this_run: set[int] = set()  # id() of entities already given IMPPAT attributes in this run
        for p in plants:
            attrs = {"ids": [p["imppat_id"]], "names": [p["name"]], "family": p["family"], "systems": p["systems"],
                     "iucn": p["iucn"], "common_name": p["common_name"],
                     "therapeutic_uses": sorted(uses_by_plant.get(p["imppat_id"], [])),
                     "n_phytochemicals": n_chem.get(p["imppat_id"], 0)}
            e = next((plant_by_latin[t.lower()] for t in [p["name"], *p["synonyms"]] if t.lower() in plant_by_latin), None)
            if e is None:
                e = Entity(entity_type="plant", canonical_name=_fit(p["name"]), latin_name=_fit(p["name"]),
                           system="ayurveda" if "Ayurveda" in p["systems"] else None, attributes={"imppat": attrs})
                s.add(e)
                counts["plants_new"] += 1
                plant_by_latin[p["name"].lower()] = e
            else:
                if id(e) in seen_this_run:
                    # IMPPAT keeps some botanical synonyms as separate records (Commiphora mukul / C. wightii)
                    attrs = merge_plant_attrs(e.attributes["imppat"], attrs)
                    counts["imppat_records_merged_as_synonyms"] += 1
                if "Ayurveda" in attrs["systems"] and e.system is None:
                    e.system = "ayurveda"
                e.attributes = {**(e.attributes or {}), "imppat": attrs}
                counts["plants_matched"] += 1
            seen_this_run.add(id(e))
            plant_entity[p["imppat_id"]] = e
            for syn in p["synonyms"]:
                pending_syns.append((e, syn, "la"))
            cn = p["common_name"]
            if cn and common_freq[cn.lower()] == 1:
                pending_syns.append((e, cn, "en"))
        s.flush()

        for e, syn, lang in pending_syns:
            low = syn.lower()
            if e.id in taken.get(low, ()) or low == e.canonical_name.lower() or len(syn) > MAX_NAME or len(syn) < 3:
                continue
            if taken.get(low, set()) - {e.id}:  # already names another entity
                counts["synonyms_skipped_ambiguous"] += 1
                continue
            s.add(EntitySynonym(entity_id=e.id, synonym=syn, language=lang))
            taken[low].add(e.id)
            counts["synonyms_added"] += 1

        # --- phytochemicals ---
        chem_entity: dict[str, Entity] = {}
        for cid in sorted({c for _, c in pc}):
            c = chems[cid]
            key = ("phytochemical", _fit(c["name"]).lower())
            e = by_key.get(key)
            if e is None:
                e = Entity(entity_type="phytochemical", canonical_name=_fit(c["name"]),
                           description=c["name"] if len(c["name"]) > MAX_NAME else None,
                           attributes={"imppat": {"ids": [cid], "pubchem_cid": c["pubchem_cid"], "inchikey": c["inchikey"]}})
                s.add(e)
                by_key[key] = e
                counts["phytochemicals_new"] += 1
            else:
                imp = (e.attributes or {}).get("imppat", {})
                if cid not in imp.get("ids", []):
                    e.attributes = {**(e.attributes or {}), "imppat": {
                        "ids": [*imp.get("ids", []), cid], "pubchem_cid": imp.get("pubchem_cid") or c["pubchem_cid"],
                        "inchikey": imp.get("inchikey") or c["inchikey"]}}
                counts["phytochemicals_matched"] += 1
            chem_entity[cid] = e

        # --- therapeutic uses ---
        use_entity: dict[str, Entity] = {}
        for use in sorted({u for _, u in pu}):
            cond = cond_by_term.get(use.lower())
            if cond is not None:
                use_entity[use] = cond
                counts["uses_linked_to_conditions"] += 1
                continue
            key = ("therapeutic_use", display_name(use).lower())
            e = by_key.get(key)
            if e is None:
                e = Entity(entity_type="therapeutic_use", canonical_name=_fit(display_name(use)),
                           attributes={"imppat": {"term": use}})
                s.add(e)
                by_key[key] = e
                counts["therapeutic_uses_new"] += 1
            use_entity[use] = e
        s.flush()

        constituent_rows = [{"src": plant_entity[p].id, "dst": chem_entity[c].id, "props": {"parts": parts, "source": "IMPPAT 2.0"}}
                            for (p, c), parts in pc.items()]
        use_rows = [{"src": plant_entity[p].id, "dst": use_entity[u].id, "props": {"imppat": True, "imppat_parts": parts}}
                    for (p, u), parts in pu.items()]
        touched = {e.id: e for e in [*plant_entity.values(), *chem_entity.values(), *use_entity.values()]}
        node_rows = [{"eid": e.id, "entity_type": e.entity_type, "name": e.canonical_name, "latin_name": e.latin_name,
                      "sanskrit_name": e.sanskrit_name, "system": e.system} for e in touched.values()]

    counts.update(imppat_plants=len(plants), plant_constituent_pairs=len(constituent_rows), plant_use_pairs=len(use_rows))
    if graph:
        log(f"  Neo4j: {len(node_rows)} nodes, {len(constituent_rows)} HAS_CONSTITUENT, {len(use_rows)} TRADITIONALLY_USED_FOR …")
        neo4j_store.ensure_constraints()
        neo4j_store.upsert_entities(node_rows)
        neo4j_store.upsert_relations("HAS_CONSTITUENT", constituent_rows)
        neo4j_store.upsert_relations("TRADITIONALLY_USED_FOR", use_rows)
    with session_scope() as s:  # database totals, so a re-run reports the whole import rather than "0 new"
        has_imppat = Entity.attributes.has_key("imppat")
        totals = {
            "imppat_plants": len(plants),
            "plant_entities": s.scalar(select(func.count()).select_from(Entity).where(Entity.entity_type == "plant", has_imppat)),
            "ayurveda_plant_entities": s.scalar(select(func.count()).select_from(Entity).where(
                Entity.entity_type == "plant", has_imppat, Entity.system == "ayurveda")),
            "phytochemicals": s.scalar(select(func.count()).select_from(Entity).where(
                Entity.entity_type == "phytochemical", has_imppat)),
            "therapeutic_uses": s.scalar(select(func.count()).select_from(Entity).where(Entity.entity_type == "therapeutic_use")),
            "uses_linked_to_conditions": counts["uses_linked_to_conditions"],
            "plant_constituent_pairs": len(constituent_rows),
            "plant_use_pairs": len(use_rows),
        }
    record_import("imppat-2.0", name="IMPPAT 2.0 (Indian Medicinal Plants, Phytochemistry And Therapeutics)",
                  version="2.0 (batch download)", url="https://cb.imsc.res.in/imppat/", licence=LICENCE, citation=CITATION,
                  counts=totals, notes=("Ayurveda plants only" if ayurveda_only else "all plants")
                  + "; uses that are not conditions are stored as therapeutic_use entities")
    return {**dict(counts), **{f"total_{k}": v for k, v in totals.items()}}
