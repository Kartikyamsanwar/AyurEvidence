"""openFDA (free public API): drug labels, FAERS drug adverse events, CAERS supplement adverse events."""

import time

import httpx

from app.config import get_settings

BASE = "https://api.fda.gov"
LABEL_SECTIONS = (
    "boxed_warning",
    "indications_and_usage",
    "contraindications",
    "warnings_and_cautions",
    "warnings",
    "adverse_reactions",
    "drug_interactions",
)


def _get(path: str, params: dict) -> dict | None:
    key = get_settings().openfda_api_key
    if key:
        params = {**params, "api_key": key}
    for attempt in range(3):
        r = httpx.get(f"{BASE}{path}", params=params, timeout=40)
        if r.status_code == 404:  # openFDA returns 404 for "no matches"
            return None
        if r.status_code == 429 or r.status_code >= 500:
            time.sleep(2 * (attempt + 1))
            continue
        r.raise_for_status()
        return r.json()
    return None


def drug_label(generic_name: str) -> dict | None:
    data = _get("/drug/label.json", {"search": f'openfda.generic_name:"{generic_name}"', "limit": 1})
    if not data or not data.get("results"):
        return None
    res = data["results"][0]
    openfda = res.get("openfda", {})
    sections = {}
    for s in LABEL_SECTIONS:
        if res.get(s):
            sections[s] = " ".join(res[s])
    return {
        "set_id": res.get("set_id"),
        "id": res.get("id"),
        "effective_time": res.get("effective_time"),
        "brand_name": (openfda.get("brand_name") or [None])[0],
        "generic_name": (openfda.get("generic_name") or [generic_name])[0],
        "manufacturer": (openfda.get("manufacturer_name") or [None])[0],
        "sections": sections,
        "url": f"https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid={res.get('set_id')}",
    }


def faers_top_reactions(generic_name: str, limit: int = 10) -> list[dict]:
    data = _get(
        "/drug/event.json",
        {"search": f'patient.drug.openfda.generic_name:"{generic_name}"', "count": "patient.reaction.reactionmeddrapt.exact", "limit": limit},
    )
    return [{"event": r["term"].title(), "count": r["count"]} for r in (data or {}).get("results", [])]


def caers_top_reactions(product_term: str, limit: int = 10) -> list[dict]:
    """CAERS covers foods & dietary supplements (incl. many Ayurvedic herbal products)."""
    data = _get(
        "/food/event.json",
        {"search": f'products.name_brand:"{product_term}"', "count": "reactions.exact", "limit": limit},
    )
    return [{"event": r["term"].title(), "count": r["count"]} for r in (data or {}).get("results", [])]
