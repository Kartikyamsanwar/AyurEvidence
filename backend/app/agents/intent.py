"""Query/Intent agent: rule-based intent classification + spaCy terminology normalisation + routing.

Intents: symptom (user describes a complaint: "I have a fever, what should I do?"), safety, comparative,
analysis (Prakriti dataset questions) and general. Symptom queries whose wording matches no known condition are
mapped to the closest condition by embedding similarity; if nothing is close, the Modern agent looks the symptom
up live in MedlinePlus.
"""

import re
import time
from functools import lru_cache

import numpy as np
from sqlalchemy import select

from app.db import neo4j_store
from app.db.models import Entity
from app.db.postgres import session_scope
from app.services import embeddings
from app.services.terminology import terminology

SAFETY = re.compile(r"\b(safe|safety|side[- ]?effects?|adverse|toxic\w*|interact\w*|contraindicat\w*|risk|harm\w*|"
                    r"danger\w*|liver|kidney|pregnan\w*|together with|along with|combine\w*)\b", re.I)
COMPARATIVE = re.compile(r"\b(compare\w*|comparison|vs\.?|versus|better|than|difference|differ|instead of|alternative|"
                         r"allopath\w*|conventional|evidence for)\b", re.I)
ANALYSIS = re.compile(r"\b(prakriti|constitution|questionnaire|feature\w*|associat\w*|predict\w*|classif\w*)\b", re.I)
SYMPTOM = re.compile(r"\b(i have|i've got|i am having|i'm having|i am suffering|suffering from|i feel|feeling|"
                     r"what should i do|what can i (do|take)|how (do|can) i (treat|cure|get rid|manage|reduce|stop)|"
                     r"remed(y|ies)|home remed\w*|treatment for|cure for|medicine for|help with|"
                     r"my (child|son|daughter|baby|mother|father|wife|husband) (has|is)|pain in|since \d+ days?)\b", re.I)

# Situations where the right answer is "get medical help now", before any evidence comparison.
EMERGENCY = [
    (re.compile(r"\bchest pain|pain in (my )?chest\b", re.I), "chest pain"),
    (re.compile(r"\b(can'?t|cannot|difficulty|trouble|hard to) breath\w*|shortness of breath|breathless\w*\b", re.I), "difficulty breathing"),
    (re.compile(r"\b(unconscious|fainted|passed out|unresponsive|seizure|convulsion|fits)\b", re.I), "loss of consciousness or seizure"),
    (re.compile(r"\bstiff neck\b", re.I), "fever with a stiff neck"),
    (re.compile(r"\b(blood in (vomit|stool|urine)|vomiting blood|coughing (up )?blood|severe bleeding)\b", re.I), "bleeding"),
    (re.compile(r"\b(suicid\w*|kill myself|self[- ]harm|end my life)\b", re.I), "thoughts of self-harm"),
    (re.compile(r"\b(slurred speech|face droop\w*|one side (of )?(my )?body (is )?(weak|numb))\b", re.I), "possible stroke signs"),
    (re.compile(r"\b(10[4-9](\.\d)?\s*°?\s*f|4[1-3](\.\d)?\s*°?\s*c)\b", re.I), "very high temperature"),
    (re.compile(r"\b(newborn|infant|baby)\b.*\bfever\b|\bfever\b.*\b(newborn|infant|baby)\b", re.I), "fever in an infant"),
    (re.compile(r"\b(poison\w*|overdose)\b", re.I), "possible poisoning or overdose"),
]
SYMPTOM_SIM_THRESHOLD = 0.62


def emergency_flags(query: str) -> list[str]:
    return [label for pat, label in EMERGENCY if pat.search(query)]


def classify(query: str, mentions) -> str:
    types = {m.entity_type for m in mentions}
    has_treatment = bool(types & {"plant", "formulation", "drug"})
    has_condition = "condition" in types
    if (ANALYSIS.search(query) or re.search(r"\bdosha\b", query, re.I)) and not has_treatment and not SYMPTOM.search(query):
        return "analysis"
    if has_treatment and SAFETY.search(query):
        return "safety"
    if has_treatment and COMPARATIVE.search(query):
        return "comparative"
    if SYMPTOM.search(query):
        return "symptom"
    if COMPARATIVE.search(query):
        return "comparative"
    if SAFETY.search(query):
        return "safety"
    if has_condition and not has_treatment:
        return "symptom"
    return "general"


@lru_cache
def _condition_index() -> tuple[list[int], list[str], np.ndarray]:
    with session_scope() as s:
        conds = s.scalars(select(Entity).where(Entity.entity_type == "condition")).all()
        ids = [c.id for c in conds]
        names = [c.canonical_name for c in conds]
        docs = [f"{c.canonical_name}: {', '.join(x.synonym for x in c.synonyms)}" for c in conds]
    vecs = np.array(embeddings.embed_passages(docs))
    return ids, names, vecs / np.linalg.norm(vecs, axis=1, keepdims=True)


def nearest_condition(query: str) -> tuple[int, str, float] | None:
    ids, names, vecs = _condition_index()
    if not ids:
        return None
    q = np.array(embeddings.embed_query(query))
    sims = vecs @ (q / np.linalg.norm(q))
    i = int(sims.argmax())
    return (ids[i], names[i], float(sims[i])) if sims[i] >= SYMPTOM_SIM_THRESHOLD else None


def intent_node(state) -> dict:
    t0 = time.perf_counter()
    q = state["query"]
    mentions = terminology().extract(q)
    intent = classify(q, mentions)
    treatment_ids = [m.entity_id for m in mentions if m.entity_type in ("plant", "formulation", "drug")]
    condition_ids = [m.entity_id for m in mentions if m.entity_type == "condition"]
    out_mentions = [m.__dict__ for m in mentions]
    notes = []

    if intent == "symptom" and not condition_ids:
        hit = nearest_condition(q)
        if hit:
            condition_ids = [hit[0]]
            out_mentions.append({"entity_id": hit[0], "entity_type": "condition", "canonical_name": hit[1], "system": None,
                                 "text": f"(semantic match {hit[2]:.2f})"})
            notes.append(f"mapped to '{hit[1]}' by embedding similarity ({hit[2]:.2f})")
        else:
            notes.append("no known condition matched — MedlinePlus will be searched live")

    comparators: list[int] = []
    if condition_ids:
        try:  # modern comparators for the condition, from the knowledge graph
            rows = neo4j_store.run(
                "MATCH (d:Drug)-[:INDICATED_FOR]->(c:Condition) WHERE c.eid IN $cids RETURN DISTINCT d.eid AS eid",
                cids=condition_ids,
            )
            comparators = [r["eid"] for r in rows if r["eid"] not in treatment_ids]
        except Exception:
            comparators = []
    elif treatment_ids and intent == "comparative":
        try:  # infer the condition from what the treatment is used/studied for
            rows = neo4j_store.run(
                "MATCH (t)-[:TRADITIONALLY_USED_FOR|STUDIED_FOR|INDICATED_FOR]->(c:Condition) WHERE t.eid IN $tids "
                "OPTIONAL MATCH (d:Drug)-[:INDICATED_FOR]->(c) RETURN c.eid AS cid, collect(DISTINCT d.eid) AS drugs",
                tids=treatment_ids,
            )
            comparators = sorted({d for r in rows for d in r["drugs"] if d not in treatment_ids})[:4]
        except Exception:
            pass

    urgent = emergency_flags(q)
    route = {"analysis": ["data_analysis"]}.get(intent, ["ayurveda_evidence", "modern_evidence"])
    return {
        "intent": intent,
        "mentions": out_mentions,
        "treatment_ids": treatment_ids,
        "condition_ids": condition_ids,
        "comparator_drug_ids": comparators,
        "urgent": urgent,
        "trace": [{
            "agent": "Query/Intent",
            "summary": f"intent={intent}; entities: " + (", ".join(f"{m['canonical_name']} ({m['entity_type']})" for m in out_mentions) or "none")
                       + (f"; comparators: {len(comparators)}" if comparators else "") + (f"; {'; '.join(notes)}" if notes else "")
                       + (f"; URGENT: {', '.join(urgent)}" if urgent else ""),
            "output": {"intent": intent, "mentions": out_mentions, "route": route, "comparator_drug_ids": comparators, "urgent": urgent},
            "latency_ms": int((time.perf_counter() - t0) * 1000),
        }],
    }
