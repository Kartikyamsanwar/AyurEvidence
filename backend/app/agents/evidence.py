"""Evidence agents: Ayurveda Evidence, Modern Medicine Evidence, Evidence Retrieval (merge + rerank),
Safety / Pharmacovigilance, and Evidence Normalization."""

import re
import time

from sqlalchemy import or_, select

from app.config import get_settings
from app.db import neo4j_store, qdrant_store
from app.db.models import Entity, EvidenceItem, SafetySignal
from app.db.postgres import session_scope
from app.ingest.chunking import truncate_words
from app.services import embeddings, openfda

SCHEMA_FIELDS = (
    "evidence_id", "treatment", "system", "intended_use", "benefit", "adverse_effect", "contraindication",
    "interaction", "evidence_type", "evidence_level", "source", "citation", "page_section", "confidence",
)


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)


def load_evidence(evidence_ids: list[str]) -> dict[str, dict]:
    if not evidence_ids:
        return {}
    with session_scope() as s:
        rows = s.scalars(select(EvidenceItem).where(EvidenceItem.evidence_id.in_(set(evidence_ids)))).all()
        out = {}
        for e in rows:
            out[e.evidence_id] = {
                "evidence_id": e.evidence_id, "treatment": e.treatment, "treatment_entity_id": e.treatment_entity_id,
                "system": e.system, "intended_use": e.intended_use, "condition_entity_id": e.condition_entity_id,
                "benefit": e.benefit, "adverse_effect": e.adverse_effect, "contraindication": e.contraindication,
                "interaction": e.interaction, "evidence_type": e.evidence_type, "evidence_level": e.evidence_level,
                "source": {"id": e.source.id, "type": e.source.source_type, "title": e.source.title, "url": e.source.url,
                           "year": e.source.year, "pmid": e.source.pmid, "curation_status": e.source.curation_status},
                "citation": e.citation, "page_section": e.page_section, "confidence": e.confidence,
                "text": e.passage.text if e.passage else "",
            }
        return out


def _hits_to_evidence(hits: list[dict], retrieved_by: str) -> list[dict]:
    best: dict[str, float] = {}
    for h in hits:
        for ev_id in h.get("evidence_ids") or []:
            best[ev_id] = max(best.get(ev_id, -1.0), h["score"])
    ev = load_evidence(list(best))
    return [{**ev[i], "retrieval_score": round(best[i], 4), "retrieved_by": retrieved_by} for i in best if i in ev]


def _search(query, system, entity_ids, limit=14):
    hits = []
    if entity_ids:
        hits += qdrant_store.search(query, system=system, entity_ids=entity_ids, limit=limit)
    hits += qdrant_store.search(query, system=system, limit=limit // 2)
    return hits


# ---------------- Ayurveda Evidence agent ----------------
def ayurveda_node(state) -> dict:
    t0 = time.perf_counter()
    ay_treat = [m["entity_id"] for m in state.get("mentions", []) if m["system"] == "ayurveda" and m["entity_type"] in ("plant", "formulation")]
    cond = state.get("condition_ids", [])
    graph_ctx, graph_note = [], ""
    try:
        if not ay_treat and cond:  # condition-only query: find Ayurvedic treatments for it in the graph
            rows = neo4j_store.run(
                "MATCH (t)-[:TRADITIONALLY_USED_FOR|STUDIED_FOR]->(c:Condition) WHERE c.eid IN $cids AND (t:Plant OR t:Formulation) "
                "RETURN DISTINCT t.eid AS eid LIMIT 6", cids=cond)
            ay_treat = [r["eid"] for r in rows]
            graph_note = f"; graph suggested {len(ay_treat)} Ayurvedic treatments for the condition"
        if ay_treat:
            graph_ctx = neo4j_store.graph_facts(ay_treat)
    except Exception as e:
        graph_note = f"; graph unavailable ({type(e).__name__})"
    hits = _search(state["query"], "ayurveda", ay_treat + cond)
    ev = _hits_to_evidence(hits, "ayurveda_evidence")
    return {
        "ayurveda_hits": ev,
        "graph_context": graph_ctx,
        "trace": [{"agent": "Ayurveda Evidence", "summary": f"{len(ev)} evidence items from Ayurveda corpus, {len(graph_ctx)} graph facts{graph_note}",
                   "output": {"evidence_ids": [e["evidence_id"] for e in ev], "graph_facts": len(graph_ctx)}, "latency_ms": _ms(t0)}],
    }


# ---------------- Modern Medicine Evidence agent ----------------
def _live_openfda(drug_ids: list[int]) -> list[str]:
    """Fetch FDA labels on demand for drugs we have no label evidence for yet."""
    from app.ingest.indexer import LIVE_INDEX_LIMIT, index_pending
    from app.ingest.seed import Seeder, slug

    fetched = []
    with session_scope() as s:
        drugs = s.scalars(select(Entity).where(Entity.id.in_(drug_ids), Entity.entity_type == "drug")).all()
        missing = [d for d in drugs if not s.scalar(select(EvidenceItem.evidence_id).where(EvidenceItem.evidence_id.like(f"FDA-{slug(d.canonical_name)}-%")).limit(1))]
        missing = [(d.id, d.canonical_name) for d in missing]
    for did, name in missing[:2]:
        label = openfda.drug_label(name.lower())
        if not label:
            continue
        with session_scope() as s:
            Seeder(log=lambda *_: None)._add_label(s, {"name": name, "indicated_for": []}, did, label)
        fetched.append(name)
    if fetched:
        index_pending(lambda *_: None, limit=LIVE_INDEX_LIMIT)
    return fetched


def modern_node(state) -> dict:
    t0 = time.perf_counter()
    drug_ids = [m["entity_id"] for m in state.get("mentions", []) if m["entity_type"] == "drug"] + state.get("comparator_drug_ids", [])
    note = ""
    try:
        live = _live_openfda(drug_ids) if drug_ids else []
        if live:
            note = f"; fetched live openFDA labels: {', '.join(live)}"
    except Exception as e:
        note = f"; openFDA live lookup failed ({type(e).__name__})"
    out: dict = {}
    guidance_ids: list[str] = []
    if state.get("intent") == "symptom":
        guidance_ids, gnote, new_cond = _ensure_guidance(state)
        note += gnote
        if new_cond:
            out["condition_ids"] = [new_cond]
    hits = _search(state["query"], "modern", drug_ids + state.get("condition_ids", []))
    ev = _hits_to_evidence(hits, "modern_evidence")
    have = {e["evidence_id"] for e in ev}
    pinned = load_evidence([g for g in guidance_ids if g not in have])
    ev = [{**e, "retrieval_score": 1.0, "retrieved_by": "medlineplus"} for e in pinned.values()] + ev
    return {
        **out,
        "modern_hits": ev,
        "guidance_ids": guidance_ids,
        "trace": [{"agent": "Modern Medicine Evidence", "summary": f"{len(ev)} evidence items from modern corpus (PubMed / FDA labels"
                   f"{' / MedlinePlus' if guidance_ids else ''}){note}",
                   "output": {"evidence_ids": [e["evidence_id"] for e in ev], "comparator_drug_ids": drug_ids,
                              "guidance_ids": guidance_ids}, "latency_ms": _ms(t0)}],
    }


_FILLER = re.compile(r"\b(i|i'm|i've|im|have|has|had|got|am|is|are|a|an|the|my|me|what|should|do|can|could|how|to|"
                     r"take|treat|cure|get|rid|of|for|with|since|days?|weeks?|feeling|feel|suffering|from|please|"
                     r"help|remed(y|ies)|home|medicine|what's|it|and|or|very|bad|little|mild|some)\b", re.I)


def _ensure_guidance(state) -> tuple[list[str], str, int | None]:
    """MedlinePlus guidance for the condition(s); fetched live when missing. For a symptom we have never seen,
    the topic becomes a new condition entity (and its id is returned so downstream agents can use it)."""
    from app.ingest.guidance import ensure_condition_entity, fetch_for_condition, guidance_evidence_id, ingest_topic
    from app.ingest.indexer import LIVE_INDEX_LIMIT, index_pending
    from app.services import medlineplus

    ids, fetched, new_cond = [], [], None
    try:
        with session_scope() as s:
            conds = [(c.id, c.canonical_name) for c in s.scalars(select(Entity).where(Entity.id.in_(state.get("condition_ids") or [-1])))]
            existing = set(s.scalars(select(EvidenceItem.evidence_id).where(
                EvidenceItem.evidence_id.in_([guidance_evidence_id(n) for _, n in conds] or ["-"]))))
        for cid, name in conds:
            ev_id = guidance_evidence_id(name)
            if ev_id not in existing:
                ev_id = fetch_for_condition(cid, name)
                if ev_id:
                    fetched.append(name)
            if ev_id:
                ids.append(ev_id)
        if not conds:  # unknown symptom: look it up by its key words
            term = re.sub(r"\s+", " ", _FILLER.sub(" ", re.sub(r"[^\w\s']", " ", state["query"]))).strip()
            topic = medlineplus.best_topic(term) if term else None
            if topic:
                new_cond, cname = ensure_condition_entity(topic)
                ev_id = ingest_topic(topic, new_cond, cname)
                ids.append(ev_id)
                fetched.append(f"{cname} (new condition)")
                from app.agents.intent import _condition_index
                from app.services.terminology import terminology

                _condition_index.cache_clear()
                terminology().load()
        if fetched:
            index_pending(lambda *_: None, limit=LIVE_INDEX_LIMIT)
    except Exception as e:
        return ids, f"; MedlinePlus lookup failed ({type(e).__name__})", None
    return ids, (f"; fetched live MedlinePlus guidance: {', '.join(fetched)}" if fetched else ""), new_cond


# ---------------- Evidence Retrieval agent (merge / dedupe / rerank) ----------------
RERANK_CANDIDATES = 24
RELEVANCE_WINDOW = 4.0   # keep items within this many logits of the system's best item …
RELEVANCE_FLOOR = -7.0   # … but never below this absolute cross-encoder score
MIN_PER_SYSTEM = 2


def rerank_evidence(query: str, items: list[dict]) -> list[dict]:
    if not items:
        return []
    items = sorted(items, key=lambda e: -(e.get("retrieval_score") or 0))[:RERANK_CANDIDATES]
    scores = embeddings.rerank(query, [truncate_words(f"{e['treatment']}. {e['text']}", 160) for e in items])
    for e, sc in zip(items, scores):
        e["rerank_score"] = round(sc, 4)
    return sorted(items, key=lambda e: -e["rerank_score"])


def system_query(state, system: str) -> str:
    """Each side is reranked against its own view of the question: Ayurvedic treatment names are removed from the
    modern-side query (modern sources rarely mention them), and modern comparator names are appended."""
    q = state["query"]
    if state.get("intent") == "symptom" and state.get("condition_ids"):
        with session_scope() as s:
            names = s.scalars(select(Entity.canonical_name).where(Entity.id.in_(state["condition_ids"]))).all()
        if names:
            return f"treatment and management of {' and '.join(names).lower()}"
    if system == "modern":
        for m in state.get("mentions", []):
            if m["system"] == "ayurveda" and m["entity_type"] in ("plant", "formulation"):
                q = re.sub(re.escape(m["text"]), " ", q, flags=re.I)
        with session_scope() as s:
            names = s.scalars(select(Entity.canonical_name).where(Entity.id.in_(state.get("comparator_drug_ids", []) or [-1]))).all()
        if names:
            q = f"{q} ({', '.join(names)})"
    return re.sub(r"\s+", " ", q).strip()


def _keep_relevant(ranked: list[dict], k: int) -> list[dict]:
    if not ranked:
        return []
    top = ranked[0]["rerank_score"]
    keep = [e for i, e in enumerate(ranked)
            if i < MIN_PER_SYSTEM or e["rerank_score"] >= max(top - RELEVANCE_WINDOW, RELEVANCE_FLOOR)]
    return keep[:k]


def off_condition_claim(e: dict, conds: set[int]) -> bool:
    """A traditional claim about a different condition than the one asked about.

    All traditional claims of a herb share one seed passage, so retrieving it for "Shunthi for headache" also brings
    Shunthi's osteoarthritis and rheumatoid-arthritis claims; those must not be cited for headache. Claims tied to no
    specific condition are kept.
    """
    return (bool(conds) and e.get("evidence_type") == "traditional_claim"
            and e.get("condition_entity_id") is not None and e["condition_entity_id"] not in conds)


def merge_node(state) -> dict:
    t0 = time.perf_counter()
    k = max(3, get_settings().retrieval_top_k // 2 + 1)
    by_system: dict[str, dict[str, dict]] = {"ayurveda": {}, "modern": {}}
    for e in state.get("ayurveda_hits", []) + state.get("modern_hits", []):
        by_system[e["system"]].setdefault(e["evidence_id"], e)
    guidance = set(state.get("guidance_ids") or [])
    conds = set(state.get("condition_ids") or [])
    symptom = state.get("intent") == "symptom" and conds
    # rerank and filter each system separately, so neither side crowds out the other
    bundle, dropped = [], 0
    for system, items in by_system.items():
        cands = list(items.values())
        off = [e for e in cands if off_condition_claim(e, conds)]
        if off:
            dropped += len(off)
            cands = [e for e in cands if not off_condition_claim(e, conds)]
        if symptom:  # a symptom answer should only contain evidence about that condition
            on_topic = [e for e in cands if e.get("condition_entity_id") in conds or e["evidence_id"] in guidance]
            dropped += len(cands) - len(on_topic)
            cands = on_topic or cands
        pinned = [e for e in cands if e["evidence_id"] in guidance]
        ranked = rerank_evidence(system_query(state, system), [e for e in cands if e["evidence_id"] not in guidance])
        kept = _keep_relevant(ranked, k)
        dropped += len(ranked) - len(kept)
        for e in pinned:
            e["rerank_score"] = max([x["rerank_score"] for x in kept] + [10.0])
        bundle += pinned + kept
    bundle.sort(key=lambda e: -e["rerank_score"])
    for i, e in enumerate(bundle):
        e["rank"] = i + 1
    n = sum(len(v) for v in by_system.values())
    return {
        "bundle": bundle,
        "trace": [{"agent": "Evidence Retrieval", "summary": f"merged {n} unique items -> bundle of {len(bundle)} after per-system "
                   f"cross-encoder rerank ({dropped} below relevance threshold)",
                   "output": {"bundle": [e["evidence_id"] for e in bundle]}, "latency_ms": _ms(t0)}],
    }


# ---------------- Safety / Pharmacovigilance agent ----------------
def safety_scope(state, bundle: list[dict]) -> set[int]:
    """Treatments whose safety evidence belongs in the answer: those named in the question, the comparator drugs the
    intent agent chose, and, for symptom questions, the treatments the report presents for the asked condition.

    Not every treatment that happens to appear in the retrieved bundle: a question about Shatavari's safety must not
    surface atorvastatin's contraindications just because an atorvastatin item was retrieved.
    """
    scope = set(state.get("treatment_ids", [])) | set(state.get("comparator_drug_ids", []))
    conds = set(state.get("condition_ids") or [])
    if state.get("intent") == "symptom" and conds:
        scope |= {e["treatment_entity_id"] for e in bundle
                  if e.get("treatment_entity_id") and e.get("condition_entity_id") in conds}
    return scope


def safety_node(state) -> dict:
    t0 = time.perf_counter()
    bundle = state.get("bundle", [])
    treat_ids = safety_scope(state, bundle)
    mentioned = set(state.get("treatment_ids", []))
    with session_scope() as s:
        cand = s.scalars(select(EvidenceItem.evidence_id).where(
            EvidenceItem.treatment_entity_id.in_(treat_ids),
            or_(EvidenceItem.adverse_effect.is_not(None), EvidenceItem.interaction.is_not(None),
                EvidenceItem.contraindication.is_not(None), EvidenceItem.evidence_type == "pharmacovigilance"),
        )).all() if treat_ids else []
        signals = s.scalars(select(SafetySignal).where(
            or_(SafetySignal.entity_id.in_(treat_ids), SafetySignal.other_entity_id.in_(treat_ids)),
            SafetySignal.signal_type == "interaction")).all() if treat_ids else []
        names = {e.id: e.canonical_name for e in s.scalars(select(Entity).where(Entity.id.in_(
            treat_ids | {x.entity_id for x in signals} | {x.other_entity_id for x in signals if x.other_entity_id})))}
        interactions, seen_pairs = [], set()
        for x in signals:
            pair = (x.entity_id, x.other_entity_id)
            if pair in seen_pairs and not x.evidence_id:
                continue
            seen_pairs.add(pair)
            interactions.append({
                "treatment": names.get(x.entity_id), "drug": names.get(x.other_entity_id), "effect": x.event,
                "evidence_id": x.evidence_id, "curation": (x.details or {}).get("curation", "literature"),
                "both_in_query": x.entity_id in mentioned and x.other_entity_id in mentioned,
            })
    ev = load_evidence(list(cand))
    names_str = ", ".join(sorted({e["treatment"] for e in ev.values()}))
    ranked = rerank_evidence(f"adverse effects, toxicity, contraindications and drug interactions of {names_str}", list(ev.values()))
    per_treat: dict[int, int] = {}
    flagged = []
    focus = 3 if state.get("intent") == "safety" else 2
    for e in ranked:
        tid = e["treatment_entity_id"]
        if per_treat.get(tid, 0) >= focus:
            continue
        per_treat[tid] = per_treat.get(tid, 0) + 1
        flagged.append({**e, "retrieved_by": "safety_pv", "safety_flag": True})
        if len(flagged) >= 8:
            break
    existing = {e["evidence_id"] for e in bundle}
    new_bundle = [*bundle]
    for e in flagged:
        if e["evidence_id"] in existing:
            for b in new_bundle:
                if b["evidence_id"] == e["evidence_id"]:
                    b["safety_flag"] = True
        else:
            e["rank"] = len(new_bundle) + 1
            new_bundle.append(e)
    priority = [i for i in interactions if i["both_in_query"]]
    return {
        "bundle": new_bundle,
        "safety": {"flagged_evidence_ids": [e["evidence_id"] for e in flagged], "interactions": interactions,
                   "priority_interactions": priority},
        "trace": [{"agent": "Safety / Pharmacovigilance", "summary": f"{len(flagged)} safety evidence items flagged; {len(interactions)} known interactions"
                   + (f" ({len(priority)} between treatments named in the query)" if priority else ""),
                   "output": {"flagged": [e["evidence_id"] for e in flagged], "interactions": interactions}, "latency_ms": _ms(t0)}],
    }


# ---------------- Evidence Normalization agent ----------------
DISPLAY_LABEL = {
    "traditional_claim": "Traditional claim",
    "modern_clinical_evidence": "Modern clinical evidence",
    "review_evidence": "Review evidence",
    "regulatory_label": "Regulatory label",
    "pharmacovigilance": "Pharmacovigilance",
    "clinical_guidance": "Clinical guidance",
}


_FINDINGS = re.compile(r"\b(?:RESULTS?|FINDINGS|MAIN RESULTS|CONCLUSIONS?|INTERPRETATION)\s*:")


def study_excerpt(text: str, title: str | None, max_words: int = 170) -> str:
    """Title + the findings of an abstract (RESULTS onwards), for the synthesizer and verifier.

    The opening of an abstract is background and methods; quoting it made the agents report the opposite of what a
    trial found (e.g. "no significant TSH change" for a trial with p < 0.001). The conclusion is always kept: when the
    findings are too long, words are dropped from the front of the results.
    """
    text = (text or "").strip()
    title = (title or "").strip().rstrip(".")
    body = text[len(title):].lstrip(" .") if title and text.lower().startswith(title.lower()) else text
    m = _FINDINGS.search(body)
    words = (body[m.start():] if m else body).split()
    if len(words) > max_words:
        words = ["…", *words[-max_words:]]
    findings = " ".join(words)
    return f"{title}. {findings}" if title else findings


def normalize_node(state) -> dict:
    t0 = time.perf_counter()
    normalized, problems = [], []
    for e in state.get("bundle", []):
        row = {f: e.get(f) for f in SCHEMA_FIELDS}
        if e["evidence_id"].startswith("PM-"):
            text = study_excerpt(e.get("text") or "", (e.get("source") or {}).get("title"))
        else:  # guidance summaries are short and every sentence matters to the verifier; labels/reports are trimmed
            text = truncate_words(e.get("text") or "", 360 if e["evidence_type"] == "clinical_guidance" else 140)
        row.update({
            "text": text,
            "display_label": DISPLAY_LABEL.get(e["evidence_type"], e["evidence_type"]),
            "rank": e.get("rank"), "retrieved_by": e.get("retrieved_by"), "retrieval_score": e.get("retrieval_score"),
            "rerank_score": e.get("rerank_score"), "safety_flag": bool(e.get("safety_flag")),
            "treatment_entity_id": e.get("treatment_entity_id"),
        })
        if not row["citation"] or not row["text"]:
            problems.append(row["evidence_id"])
            continue
        normalized.append(row)
    return {
        "bundle": normalized,
        "trace": [{"agent": "Evidence Normalization", "summary": f"{len(normalized)} schema-conformant items" + (f"; dropped {len(problems)} incomplete" if problems else ""),
                   "output": {"fields": list(SCHEMA_FIELDS), "dropped": problems}, "latency_ms": _ms(t0)}],
    }
