"""Independent Evidence Verification agent (no tools).

Sees ONLY each claim and the text of the evidence it cites — never the Synthesis agent's reasoning,
the user's question or any ground-truth labels.
"""

import math
import re
import time

from app.services import embeddings, llm

SYSTEM = """You are an independent evidence verifier. For each claim you receive only the claim and the evidence
passages it cites. Decide whether the cited evidence supports the claim. Do not use outside knowledge.

Verdicts:
- SUPPORTED: every factual element of the claim is stated or directly implied by the cited evidence.
- PARTIAL: the gist is supported but the claim overstates certainty, generalises, or adds a detail not in the evidence.
- UNSUPPORTED: the cited evidence does not support the claim.
- CONTRADICTED: the cited evidence says the opposite.

Return JSON: {"verdicts": [{"claim_index": <int>, "verdict": "...", "failure_type": null | "not_supported" |
"overclaim" | "contradicted", "rationale": "<one short sentence>"}]}"""

STOP = set("""a an the and or of for in on to with by from as at is are was were be been this that these those it its
which who whom than then into over under not no nor but also may might can could should would such their there
has have had do does did study studies trial trials evidence reported report reports concluded describe describes
classical ayurvedic sources traditional claim clinical proof label lists states including include most often
medlineplus national library medicine guidance meta-analysis systematic review randomized controlled
publication examines relation spontaneous adverse-event""".split())

RETRY_FAILURES = {"no_citation", "fabricated_id", "label_mismatch"}


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", text.lower()) if len(w) > 3 and w not in STOP}


def precheck(claim: dict, bundle_by_id: dict[str, dict]) -> dict | None:
    ids = claim.get("evidence_ids") or []
    if not ids:
        return {"verdict": "UNSUPPORTED", "failure_type": "no_citation", "support_score": 0.0, "rationale": "Claim cites no evidence."}
    missing = [i for i in ids if i not in bundle_by_id]
    if len(missing) == len(ids):
        return {"verdict": "UNSUPPORTED", "failure_type": "fabricated_id", "support_score": 0.0,
                "rationale": f"Cited id(s) {missing} are not in the evidence bundle."}
    return None


def heuristic_verdict(claim: dict, evidence: list[dict]) -> dict:
    text = " ".join(f"{e['treatment']} {e.get('intended_use') or ''} {e['text']} {e.get('adverse_effect') or ''} "
                    f"{e.get('interaction') or ''} {e.get('benefit') or ''}" for e in evidence)
    cw = _content_words(claim["text"])
    recall = len(cw & _content_words(text)) / len(cw) if cw else 0.0
    logits = embeddings.rerank(claim["text"], [e["text"] for e in evidence]) if evidence else [-10.0]
    ce = 1 / (1 + math.exp(-max(logits)))
    score = round(0.65 * recall + 0.35 * ce, 3)
    if score >= 0.6:
        v, f = "SUPPORTED", None
    elif score >= 0.42:
        v, f = "PARTIAL", "overclaim"
    else:
        v, f = "UNSUPPORTED", "not_supported"
    return {"verdict": v, "failure_type": f, "support_score": score,
            "rationale": f"lexical support {recall:.2f}, cross-encoder relevance {ce:.2f}"}


def verify_claims(claims: list[dict], bundle: list[dict], *, use_llm: bool | None = None) -> tuple[list[dict], int, int, str]:
    """Returns (verdicts aligned with claims, prompt_tokens, completion_tokens, verifier_name)."""
    by_id = {e["evidence_id"]: e for e in bundle}
    use_llm = llm.available() if use_llm is None else use_llm
    verdicts: list[dict | None] = [precheck(c, by_id) for c in claims]
    pt = ct = 0
    name = f"llm:{llm.verifier_model_name()}" if use_llm else "heuristic"

    pending = [i for i, v in enumerate(verdicts) if v is None]
    if pending and use_llm:
        blocks = []
        for i in pending:
            ev = "\n".join(f"  [{eid}] {by_id[eid]['text']}" for eid in claims[i]["evidence_ids"] if eid in by_id)
            blocks.append(f"Claim {i}: {claims[i]['text']}\nCited evidence:\n{ev}")
        try:
            data, res = llm.complete_json(SYSTEM, "\n\n".join(blocks), max_tokens=2500, model=llm.verifier_model_name())
            pt, ct = res.prompt_tokens, res.completion_tokens
            for v in data.get("verdicts", []):
                idx = int(v.get("claim_index", -1))
                if idx in pending and verdicts[idx] is None:
                    verdict = str(v.get("verdict", "UNSUPPORTED")).upper()
                    if verdict not in ("SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"):
                        verdict = "UNSUPPORTED"
                    verdicts[idx] = {"verdict": verdict, "failure_type": v.get("failure_type") if verdict != "SUPPORTED" else None,
                                     "support_score": {"SUPPORTED": 1.0, "PARTIAL": 0.5}.get(verdict, 0.0),
                                     "rationale": v.get("rationale", "")}
        except Exception as e:
            name = f"heuristic (LLM verifier error: {type(e).__name__})"
    for i in pending:
        if verdicts[i] is None:
            verdicts[i] = heuristic_verdict(claims[i], [by_id[eid] for eid in claims[i]["evidence_ids"] if eid in by_id])

    # evidence-classification check: label must match the evidence_type of something it cites
    for c, v in zip(claims, verdicts):
        cited_types = {by_id[eid]["evidence_type"] for eid in c.get("evidence_ids", []) if eid in by_id}
        if cited_types and c.get("label") and c["label"] not in cited_types and v["verdict"] == "SUPPORTED":
            v.update(verdict="PARTIAL", failure_type="label_mismatch",
                     rationale=f"Labelled {c['label']} but cites {', '.join(sorted(cited_types))}.")
        v["verifier"] = name
    return verdicts, pt, ct, name


def needs_retry(verdict: dict) -> bool:
    return verdict["verdict"] in ("UNSUPPORTED", "CONTRADICTED") or verdict.get("failure_type") in RETRY_FAILURES


def verifier_node(state) -> dict:
    t0 = time.perf_counter()
    claims = state["draft"]["claims"]
    verdicts, pt, ct, name = verify_claims(claims, state.get("bundle", []))
    failing = [{**c, "cited_evidence_ids": c["evidence_ids"], **v} for c, v in zip(claims, verdicts) if needs_retry(v)]
    counts = {k: sum(v["verdict"] == k for v in verdicts) for k in ("SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED")}
    return {
        "verdicts": verdicts, "failing": failing, "prompt_tokens": pt, "completion_tokens": ct,
        "trace": [{"agent": "Evidence Verification", "summary": f"attempt {state.get('attempt', 1)}: " +
                   ", ".join(f"{k.lower()} {n}" for k, n in counts.items() if n) + f" ({name})",
                   "output": {"verdicts": verdicts, "failing": len(failing)},
                   "latency_ms": int((time.perf_counter() - t0) * 1000), "tokens": pt + ct}],
    }
