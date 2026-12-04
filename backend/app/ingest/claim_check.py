"""Cross-check the seed traditional claims (AYU-* evidence, curation_status = seed_unverified) against IMPPAT 2.0.

IMPPAT lists, per Indian medicinal plant, therapeutic-use terms curated from traditional-medicine literature. For each
seed claim "<plant> is traditionally described for <condition>" this module reports whether IMPPAT lists that plant
for the same condition.

Matching is explicit: TERM_MAP below is a hand-reviewed list of the IMPPAT terms that count, in two tiers.
  direct   IMPPAT names the same condition (e.g. "sleeplessness/insomnia" for Insomnia)
  related  only a pharmacological action or a neighbouring condition (e.g. "hypoglycemic agents", "dysentery")
Terms whose direction is unclear are left out on purpose: "lactation" (could be suppression), "stress, physiological"
and "mental disorders" are too broad. There is no fuzzy or substring matching.

Corroboration by IMPPAT is supporting information only. It is not verification against the Ayurvedic Pharmacopoeia of
India, so this check never changes sources.curation_status. Results go to the `claim_crosschecks` table.
"""

import json
from collections import Counter

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from app.db.models import ClaimCrosscheck, Entity, EvidenceItem, Source
from app.db.postgres import init_schema, session_scope
from app.ingest.seed import KNOWLEDGE

REFERENCE = "IMPPAT 2.0"
MAP_VERSION = "2026-10-18"

# condition (our canonical name) -> {"direct": IMPPAT terms, "related": IMPPAT terms}; terms copied verbatim from the
# IMPPAT 2.0 vocabulary (IMPPAT_TherapeuticUse_Plant_Association.tsv); `unknown_map_terms` reports any that drift.
TERM_MAP: dict[str, dict[str, set[str]]] = {
    "Stress and anxiety": {
        "direct": {"anxiety", "stress, psychological"},
        "related": {"anti-anxiety agents", "tranquilizing agents"},
    },
    "Insomnia": {
        "direct": {"sleeplessness/insomnia", "sleep wake disorders"},
        "related": {"hypnotics and sedatives", "sleep aids, pharmaceutical"},
    },
    "Type 2 diabetes": {
        "direct": {"diabetes mellitus", "hyperglycemia", "glycosuria"},  # IMPPAT does not separate type 2
        "related": {"hypoglycemic agents"},
    },
    "Osteoarthritis": {
        "direct": {"osteoarthritis"},
        "related": {"arthritis", "antirheumatic agents", "rheumatic diseases"},
    },
    "Rheumatoid arthritis": {
        "direct": {"rheumatoid arthritis"},
        "related": {"arthritis", "antirheumatic agents", "rheumatic diseases"},
    },
    "Hyperlipidemia": {
        "direct": {"hyperlipidemias", "hypercholesterolemia", "lipid metabolism disorders"},
        "related": {"hypolipidemic agents", "hypocholesteremic agents", "obesity", "anti-obesity agents"},
    },
    "Hypertension": {
        "direct": {"hypertension"},
        "related": {"antihypertensive agents", "blood pressure"},
    },
    "Heart failure and angina": {
        "direct": {"angina pectoris", "angina pectoris, variant", "coronary artery disease", "myocardial ischemia"},
        "related": {"heart diseases", "cardiotonic agents", "cardiovascular diseases", "Coronary vasodilator"},
    },
    "Constipation": {
        "direct": {"constipation"},
        "related": {"laxatives", "cathartics"},
    },
    "Hyperacidity and GERD": {
        "direct": {"abnormal gastric acidity", "heartburn", "dyspepsia"},
        "related": {"antacids", "gastritis", "peptic ulcer"},
    },
    "Memory and cognition": {
        "direct": {"memory disorders", "memory impairment", "cognition", "dementia", "senile dementia", "alzheimer disease"},
        "related": {"nootropic agent"},
    },
    "Subclinical hypothyroidism": {
        "direct": set(),  # IMPPAT has no hypothyroidism term (only "antithyroid agents", the opposite action)
        "related": set(),
    },
    "Gingivitis and dental plaque": {
        "direct": {"gingivitis", "dental plaque", "periodontal diseases", "periodontitis", "gingival hemorrhage"},
        "related": {"mouthwashes", "mouth diseases", "dental caries", "tooth diseases", "toothache"},
    },
    "Nausea": {
        "direct": {"nausea", "vomiting"},
        "related": {"antiemetics"},
    },
    "Fever": {
        "direct": {"fever", "fever due to all three doṣas", "fever due to ama", "fever due to cold factors",
                   "fever due to kapha and vāta doṣa", "fever due to kapha doṣa", "fever due to pitta",
                   "fever due to vāta and pitta doṣa", "fever which lasts for one day", "fever in one side or one part of body",
                   "cough with fever", "diarrhea with fever"},
        "related": {"antipyretics"},
    },
    "Lactation insufficiency": {
        "direct": {"lactation disorders"},
        "related": set(),  # "lactation" alone does not say whether milk is promoted or suppressed
    },
    "Skin disorders": {
        "direct": {"skin diseases", "dermatitis", "eczema", "psoriasis", "acne vulgaris", "pruritus", "dermatosis",
                   "eruption of skin (disorder)", "skin diseases, infectious", "skin diseases, bacterial",
                   "scalp dermatoses", "neurodermatitis", "dermatomycoses", "skin ulcer", "leprosy and other diseases of skin"},
        "related": {"antipruritics", "dermatologic agents", "leprosy"},
    },
    "Respiratory disorders": {
        "direct": {"asthma", "bronchitis", "cough", "respiratory tract diseases", "respiratory tract infections",
                   "bronchial diseases", "whooping cough", "cough due to vitiated kapha doṣa", "cough due to vitiated vāta doṣa",
                   "cough with fever"},
        "related": {"expectorants", "antitussive agents", "bronchodilator agents"},
    },
    "General weakness": {
        "direct": {"asthenia", "debility", "weakness", "fatigue", "emaciation",
                   "increase physical endurance, strength and stamina"},
        "related": {"tonics", "rejuvenation", "muscle weakness"},
    },
    "Headache": {
        "direct": {"headache", "migraine disorders", "headache due to vitiated kapha doṣa", "temporal headache"},
        "related": set(),
    },
    "Common cold": {
        "direct": {"common cold", "rhinitis", "influenza, human"},
        "related": {"pharyngitis", "cough"},
    },
    "Diarrhea": {
        "direct": {"diarrhea", "chronic diarrhea", "diarrhea due to vitiated blood", "diarrhea due to vitiated pitta doṣa",
                   "diarrhea due to vitiated vāta doṣa", "diarrhea due to āma", "diarrhea with fever", "diarrhea, infantile"},
        "related": {"dysentery", "dysentery, amebic", "dysentery, bacillary"},
    },
}


# ---------------- pure logic (unit-tested) ----------------
def match_terms(condition: str, uses: set[str]) -> tuple[list[str], list[str]] | None:
    """-> (direct matches, related matches), or None when the condition has no map entry."""
    m = TERM_MAP.get(condition)
    if m is None:
        return None
    return sorted(m["direct"] & uses), sorted(m["related"] & uses)


def claim_status(condition: str | None, entity_type: str, uses: set[str] | None) -> tuple[str, list[str], list[str]]:
    """Status of one claim. `uses` is None when the treatment has no IMPPAT record."""
    if not condition:
        return "no_specific_use", [], []
    if uses is None:
        return ("formulation_not_in_imppat" if entity_type == "formulation" else "plant_not_in_imppat"), [], []
    matched = match_terms(condition, uses)
    if matched is None:
        return "unmapped_condition", [], []
    direct, related = matched
    if direct:
        return "corroborated", direct, related
    if related:
        return "related_only", direct, related
    return "not_listed", [], []


def breadth(uses: set[str]) -> int:
    """How many of our conditions IMPPAT lists *directly* for a plant. A plant listed for nearly everything (IMPPAT gives
    Amalaki ~200 uses) makes a match weak evidence, so the report shows this next to every corroboration."""
    return sum(1 for m in TERM_MAP.values() if m["direct"] & uses)


def unknown_map_terms(vocabulary: set[str]) -> list[str]:
    """Map terms that are not (or no longer) in IMPPAT's vocabulary, so the map can be re-reviewed after an update."""
    return sorted({t for m in TERM_MAP.values() for tier in m.values() for t in tier} - vocabulary)


# ---------------- run against the database ----------------
def _uses(entity: Entity) -> set[str] | None:
    imp = (entity.attributes or {}).get("imppat")
    return set(imp.get("therapeutic_uses") or []) if imp else None


def run_check(log=print) -> list[dict]:
    init_schema()
    rows: list[dict] = []
    with session_scope() as s:
        vocab = set()
        for (attrs,) in s.execute(select(Entity.attributes).where(Entity.entity_type == "plant")):
            vocab.update(((attrs or {}).get("imppat") or {}).get("therapeutic_uses") or [])
        if not vocab:
            raise SystemExit("No IMPPAT data in the database: run `python -m scripts.import_imppat` first.")
        if missing := unknown_map_terms(vocab):
            log(f"  ! map terms not found in IMPPAT's vocabulary (review TERM_MAP): {missing}")
        plants_by_name = {e.canonical_name: e for e in s.scalars(select(Entity).where(Entity.entity_type == "plant"))}

        claims = s.execute(
            select(EvidenceItem, Entity, Source).join(Entity, EvidenceItem.treatment_entity_id == Entity.id)
            .join(Source, EvidenceItem.source_id == Source.id)
            .where(EvidenceItem.evidence_type == "traditional_claim").order_by(EvidenceItem.evidence_id)
        ).all()
        for ev, ent, src in claims:
            uses = _uses(ent)
            status, direct, related = claim_status(ev.intended_use, ent.entity_type, uses)
            details = {"map_version": MAP_VERSION, "curation_status": src.curation_status}
            if uses is not None:
                details["breadth"] = breadth(uses)
                details["n_conditions"] = len(TERM_MAP)
                details["imppat_ids"] = ent.attributes["imppat"].get("ids") or [ent.attributes["imppat"].get("id")]
            if status == "formulation_not_in_imppat" and ev.intended_use:
                # informational only: which constituent plants IMPPAT lists for the use (not corroboration of the formula)
                parts = []
                for name in _contains(ent.canonical_name):
                    p = plants_by_name.get(name)
                    pu = _uses(p) if p else None
                    m = match_terms(ev.intended_use, pu) if pu is not None else None
                    parts.append({"plant": name, "direct": m[0] if m else [], "related": m[1] if m else []})
                details["constituents"] = parts
            rows.append({"evidence_id": ev.evidence_id, "treatment": ev.treatment, "condition": ev.intended_use,
                         "status": status, "direct_terms": direct, "related_terms": related, "details": details})
            stmt = insert(ClaimCrosscheck).values(evidence_id=ev.evidence_id, reference=REFERENCE, status=status,
                                                  direct_terms=direct, related_terms=related, details=details)
            s.execute(stmt.on_conflict_do_update(
                index_elements=["evidence_id", "reference"],
                set_={"status": status, "direct_terms": direct, "related_terms": related, "details": details,
                      "checked_at": func.now()}))
    counts = Counter(r["status"] for r in rows)
    log(f"  {len(rows)} traditional claims checked against {REFERENCE}: {dict(counts)}")
    return rows


def _contains(formulation: str) -> list[str]:
    """Constituent plants of a seed formulation, from the curated seed (knowledge.json `contains`)."""
    k = json.loads(KNOWLEDGE.read_text(encoding="utf-8"))
    return next((f.get("contains", []) for f in k["formulations"] if f["name"] == formulation), [])
