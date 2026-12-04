"""Evaluation metrics for conditions A–D.

retrieval_precision / recall     : retrieved evidence ids vs gold evidence ids
citation_precision / recall      : cited ids vs gold ids (are the citations the right sources?)
claim_support_rate               : claims judged SUPPORTED by their cited evidence
hallucination_rate               : claims UNSUPPORTED / CONTRADICTED / uncited / fabricated-id
correct_but_ungrounded_rate      : claims that are CORRECT (match a gold fact) yet NOT SUPPORTED by what they cite
                                   — the project's novel metric (cf. Wallat et al., 2024: correctness ≠ faithfulness)
evidence_classification_accuracy : claim label == evidence_type of its cited evidence
adverse_effect_f1                : adverse effects named in the report vs gold adverse effects
latency_ms, tokens

The judge is the evaluation-time verifier (heuristic by default, or EVAL_JUDGE=llm). Use a different/larger model for
the judge than the in-pipeline verifier to avoid grading condition D with its own verifier.
"""

import re

import numpy as np

from app.agents.verifier import verify_claims
from app.services import embeddings

CORRECT_SIM = 0.80  # cosine threshold for "claim matches a gold fact"


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", s.lower()).strip()


def _prf(pred: set, gold: set) -> tuple[float | None, float | None, float | None]:
    if not gold:
        return None, None, None
    tp = len(pred & gold)
    p = tp / len(pred) if pred else 0.0
    r = tp / len(gold)
    f = 2 * p * r / (p + r) if p + r else 0.0
    return round(p, 3), round(r, 3), round(f, 3)


def correctness(claims: list[dict], gold_facts: list[str]) -> list[bool]:
    if not claims or not gold_facts:
        return [False] * len(claims)
    vc = np.array(embeddings.embed_passages([c["text"] for c in claims]))
    vg = np.array(embeddings.embed_passages(gold_facts))
    vc /= np.linalg.norm(vc, axis=1, keepdims=True)
    vg /= np.linalg.norm(vg, axis=1, keepdims=True)
    return list((vc @ vg.T).max(axis=1) >= CORRECT_SIM)


def evaluate(question, payload: dict, judge_llm: bool = False) -> dict:
    report = payload["report"]
    claims = [{k: c.get(k) for k in ("text", "label", "evidence_ids", "section")} for c in report.get("claims", [])]
    bundle = report.get("evidence", [])
    gold = set(question.gold_evidence_ids or [])
    retrieved = {e["evidence_id"] for e in bundle}
    cited = {i for c in claims for i in (c.get("evidence_ids") or [])}

    rp, rr, _ = _prf(retrieved, gold)
    cp, cr, _ = _prf(cited, gold)

    verdicts, *_ = verify_claims(claims, bundle, use_llm=judge_llm)  # independent post-hoc judge
    n = len(claims)
    supported = [v["verdict"] == "SUPPORTED" for v in verdicts]
    halluc = [v["verdict"] in ("UNSUPPORTED", "CONTRADICTED") for v in verdicts]
    correct = correctness(claims, list(question.gold_facts or []))
    cbu = [c and not s for c, s in zip(correct, supported)]

    by_id = {e["evidence_id"]: e for e in bundle}
    labelled = [(c.get("label"), {by_id[i]["evidence_type"] for i in c.get("evidence_ids", []) if i in by_id}) for c in claims]
    labelled = [(lab, types) for lab, types in labelled if types]
    cls_acc = round(sum(lab in types for lab, types in labelled) / len(labelled), 3) if labelled else None

    gold_ae = {_norm(a) for a in (question.gold_adverse_effects or [])}
    if gold_ae:
        text = _norm(" ".join(c["text"] for c in claims))
        found = {a for a in gold_ae if a and a in text}
        _, _, ae_f1 = _prf(found, gold_ae) if found else (0, 0, 0.0)
        ae_recall = round(len(found) / len(gold_ae), 3)
    else:
        ae_f1 = ae_recall = None

    return {
        "n_claims": n,
        "retrieval_precision": rp, "retrieval_recall": rr,
        "citation_precision": cp, "citation_recall": cr,
        "claim_support_rate": round(sum(supported) / n, 3) if n else 0.0,
        "hallucination_rate": round(sum(halluc) / n, 3) if n else 0.0,
        "correct_rate": round(sum(correct) / n, 3) if n else 0.0,
        "correct_but_ungrounded_rate": round(sum(cbu) / n, 3) if n else 0.0,
        "evidence_classification_accuracy": cls_acc,
        "adverse_effect_f1": ae_f1, "adverse_effect_recall": ae_recall,
        "latency_ms": payload.get("latency_ms"),
        "tokens": (payload.get("prompt_tokens") or 0) + (payload.get("completion_tokens") or 0),
        "verifier_retries": max(0, (report.get("metrics", {}).get("attempts") or 1) - 1),
    }


def aggregate(rows: list[dict]) -> dict:
    keys = {k for r in rows for k, v in r.items() if isinstance(v, (int, float))}
    out = {}
    for k in sorted(keys):
        vals = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
        out[k] = round(float(np.mean(vals)), 4) if vals else None
    out["n_questions"] = len(rows)
    return out
