"""LangGraph orchestration + the four experimental conditions.

  A  Standard LLM               : one LLM call, no retrieval, no agents
  B  LLM + RAG                  : one retrieval over the merged corpus + one LLM call, no agent separation, no verifier
  C  Multi-Agent + RAG          : intent -> (ayurveda || modern) -> merge -> safety -> normalize -> synthesis
  D  Multi-Agent + RAG + Verifier: C + independent verifier, one retry on failure

            ┌─> ayurveda_evidence ─┐
  intent ───┤                      ├─> retrieval_merge -> safety -> normalize -> synthesis -> [verifier] -> finalize
            └─> modern_evidence  ──┘                                             ^______retry once_____|
       └─> data_analysis (Prakriti questions) -> finalize
"""

import time
from functools import lru_cache

from langgraph.graph import END, START, StateGraph

from app.agents import evidence as ev_agents
from app.agents.intent import intent_node
from app.agents.state import PipelineState
from app.agents.synthesis import offline_synthesis, synthesis_node
from app.agents.verifier import verifier_node, verify_claims
from app.config import get_settings
from app.db import qdrant_store
from app.services import llm


def _ms(t0):
    return int((time.perf_counter() - t0) * 1000)


def analysis_node(state) -> dict:
    from app.analysis import prakriti

    t0 = time.perf_counter()
    try:
        ds = next((d["dataset"] for d in prakriti.datasets() if not d["is_synthetic"]), "demo_synthetic")
        res = prakriti.analyse(ds)
        top = res["associations"][:5]
        best = max(res["models"], key=lambda m: m["accuracy_mean"])
        claims = [{"section": "analysis", "label": "dataset_analysis", "evidence_ids": [f"DATASET-{ds}"],
                   "text": f"In {ds} (n={res['n']}{', SYNTHETIC demo data' if res['is_synthetic'] else ''}), '{a['feature']}' shows a "
                           f"{a['strength']} association with Dosha class (Cramér's V = {a['cramers_v']}, chi-square p = {a['p_value']:.2g})."}
                  for a in top]
        claims.append({"section": "analysis", "label": "dataset_analysis", "evidence_ids": [f"DATASET-{ds}"],
                       "text": f"The best baseline classifier was {best['model']} with {best['accuracy_mean']:.0%} cross-validated accuracy "
                               f"(majority baseline {res['majority_baseline']:.0%}); these are predictive, not causal, findings."})
        draft = {"summary": res["interpretation_note"], "claims": claims}
        out = {"analysis": res, "draft": draft, "verdicts": [{"verdict": "SUPPORTED", "failure_type": None, "support_score": 1.0,
               "rationale": "Computed directly from the dataset.", "verifier": "computed"} for _ in claims]}
        summary = f"Prakriti analytics on {ds}: {len(res['associations'])} chi-square tests, {len(res['models'])} models"
    except Exception as e:
        out = {"analysis": {"error": str(e)}, "draft": {"summary": f"Analysis failed: {e}", "claims": []}, "verdicts": []}
        summary = f"failed: {e}"
    return {**out, "attempt": 1, "trace": [{"agent": "Data Analysis", "summary": summary, "output": {}, "latency_ms": _ms(t0)}]}


def _route_intent(state) -> list[str]:
    return ["data_analysis"] if state.get("intent") == "analysis" else ["ayurveda_evidence", "modern_evidence"]


def _after_synthesis(state) -> str:
    return "verifier" if state.get("use_verifier") else "finalize"


def _after_verifier(state) -> str:
    if state.get("failing") and state.get("attempt", 1) <= get_settings().max_verifier_retries:
        return "synthesis"
    return "finalize"


SEE_A_DOCTOR = ("This is evidence information, not a diagnosis or a prescription. Consult a qualified doctor or "
                "Ayurvedic physician if symptoms are severe, persistent or getting worse, or if the person is an infant, "
                "elderly, pregnant, or has a long-term illness.")


def care_advice(state) -> dict | None:
    urgent = state.get("urgent") or []
    if state.get("intent") != "symptom" and not urgent:
        return None
    from app.services.medlineplus import red_flag_sentences

    red_flags = []
    for e in state.get("bundle", []):
        if e["evidence_type"] == "clinical_guidance":
            red_flags += [{"text": s, "evidence_id": e["evidence_id"]} for s in red_flag_sentences(e.get("text") or "")]
    return {
        "urgent": urgent,
        "urgent_message": ("Your message mentions " + ", ".join(urgent) + ". This can be a medical emergency: contact a doctor "
                           "or emergency services now. Do not wait for a comparison of remedies.") if urgent else None,
        "red_flags": red_flags[:4],
        "notice": SEE_A_DOCTOR,
    }


def finalize_node(state) -> dict:
    claims = state.get("draft", {}).get("claims", [])
    verdicts = state.get("verdicts") or []
    if not verdicts and claims:  # condition C: no verifier in the loop — measure grounding post-hoc for reporting only
        verdicts, *_ = verify_claims(claims, state.get("bundle", []), use_llm=False)
        for v in verdicts:
            v["post_hoc"] = True
    merged = [{**c, "verification": v} for c, v in zip(claims, verdicts)]
    n = len(merged) or 1
    report = {
        "care_advice": care_advice(state),
        "summary": state.get("draft", {}).get("summary", ""),
        "claims": merged,
        "evidence": state.get("bundle", []),
        "safety": state.get("safety", {}),
        "graph_context": state.get("graph_context", [])[:60],
        "analysis": state.get("analysis"),
        "history": state.get("history", []),
        "metrics": {
            "claims": len(merged),
            "supported": sum(c["verification"]["verdict"] == "SUPPORTED" for c in merged),
            "partial": sum(c["verification"]["verdict"] == "PARTIAL" for c in merged),
            "unsupported": sum(c["verification"]["verdict"] in ("UNSUPPORTED", "CONTRADICTED") for c in merged),
            "claim_support_rate": round(sum(c["verification"]["verdict"] == "SUPPORTED" for c in merged) / n, 3),
            "attempts": state.get("attempt", 1),
        },
        "disclaimer": "Research prototype for comparing evidence. Not a diagnostic or prescribing tool and not a substitute "
                      "for advice from a qualified physician or Ayurvedic practitioner.",
    }
    return {"report": report}


@lru_cache
def build_graph():
    g = StateGraph(PipelineState)
    g.add_node("intent", intent_node)
    g.add_node("ayurveda_evidence", ev_agents.ayurveda_node)
    g.add_node("modern_evidence", ev_agents.modern_node)
    g.add_node("retrieval_merge", ev_agents.merge_node)
    g.add_node("safety", ev_agents.safety_node)
    g.add_node("normalize", ev_agents.normalize_node)
    g.add_node("synthesis", synthesis_node)
    g.add_node("verifier", verifier_node)
    g.add_node("data_analysis", analysis_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "intent")
    g.add_conditional_edges("intent", _route_intent, ["ayurveda_evidence", "modern_evidence", "data_analysis"])
    g.add_edge(["ayurveda_evidence", "modern_evidence"], "retrieval_merge")
    g.add_edge("retrieval_merge", "safety")
    g.add_edge("safety", "normalize")
    g.add_edge("normalize", "synthesis")
    g.add_conditional_edges("synthesis", _after_synthesis, ["verifier", "finalize"])
    g.add_conditional_edges("verifier", _after_verifier, ["synthesis", "finalize"])
    g.add_edge("data_analysis", "finalize")
    g.add_edge("finalize", END)
    return g.compile()


# ---------------- baselines ----------------
BASELINE_A_SYSTEM = """You compare Ayurveda and modern medicine for a research prototype. Answer from your own knowledge.
Return JSON: {"summary": "...", "claims": [{"section": "ayurveda|modern|safety|comparison", "text": "...",
"label": "traditional_claim|modern_clinical_evidence|review_evidence|regulatory_label|pharmacovigilance", "evidence_ids": []}]}
Give 4 to 8 single-sentence claims. No dosing or prescribing advice."""


def run_condition_a(query: str) -> dict:
    t0 = time.perf_counter()
    if not llm.available():
        return {"report": {"summary": "Condition A needs an LLM (set LLM_PROVIDER and an API key).", "claims": [], "evidence": [],
                           "metrics": {"claims": 0}}, "trace": [], "prompt_tokens": 0, "completion_tokens": 0}
    data, res = llm.complete_json(BASELINE_A_SYSTEM, f"Question: {query}", max_tokens=1000)
    claims = [{"section": c.get("section", "comparison"), "text": c.get("text", ""), "label": c.get("label"), "evidence_ids": []}
              for c in data.get("claims", []) if c.get("text")]
    verdicts, *_ = verify_claims(claims, [], use_llm=False)
    for v in verdicts:
        v["post_hoc"] = True
    merged = [{**c, "verification": v} for c, v in zip(claims, verdicts)]
    return {
        "report": {"summary": data.get("summary", ""), "claims": merged, "evidence": [], "safety": {},
                   "metrics": {"claims": len(merged), "supported": 0, "unsupported": len(merged), "claim_support_rate": 0.0, "attempts": 1}},
        "trace": [{"agent": "Standard LLM", "summary": f"{len(claims)} claims, no retrieval", "output": {}, "latency_ms": _ms(t0),
                   "tokens": res.prompt_tokens + res.completion_tokens}],
        "prompt_tokens": res.prompt_tokens, "completion_tokens": res.completion_tokens,
    }


def run_condition_b(query: str) -> dict:
    t0 = time.perf_counter()
    hits = qdrant_store.search(query, limit=get_settings().retrieval_top_k + 4)  # merged corpus, no system separation
    evidence = ev_agents._hits_to_evidence(hits, "single_rag")[: get_settings().retrieval_top_k]
    state = ev_agents.normalize_node({"bundle": evidence})
    bundle = state["bundle"]
    pt = ct = 0
    if llm.available():
        from app.agents.synthesis import llm_synthesis

        draft, res = llm_synthesis(query, bundle)
        pt, ct = res.prompt_tokens, res.completion_tokens
    else:
        draft = offline_synthesis(query, bundle)
    verdicts, *_ = verify_claims(draft["claims"], bundle, use_llm=False)
    for v in verdicts:
        v["post_hoc"] = True
    merged = [{**c, "verification": v} for c, v in zip(draft["claims"], verdicts)]
    n = len(merged) or 1
    return {
        "report": {"summary": draft["summary"], "claims": merged, "evidence": bundle, "safety": {},
                   "metrics": {"claims": len(merged), "supported": sum(c["verification"]["verdict"] == "SUPPORTED" for c in merged),
                               "unsupported": sum(c["verification"]["verdict"] in ("UNSUPPORTED", "CONTRADICTED") for c in merged),
                               "claim_support_rate": round(sum(c["verification"]["verdict"] == "SUPPORTED" for c in merged) / n, 3),
                               "attempts": 1}},
        "trace": [{"agent": "LLM + RAG", "summary": f"single retrieval: {len(bundle)} items; {len(merged)} claims", "output": {},
                   "latency_ms": _ms(t0), "tokens": pt + ct}],
        "prompt_tokens": pt, "completion_tokens": ct,
    }


def run_query(query: str, condition: str = "D", *, persist: bool = True, eval_run_id: int | None = None) -> dict:
    from app.services.persistence import save_run

    condition = condition.upper()
    t0 = time.perf_counter()
    error = None
    try:
        if condition == "A":
            result = run_condition_a(query)
        elif condition == "B":
            result = run_condition_b(query)
        else:
            result = build_graph().invoke({"query": query, "condition": condition, "use_verifier": condition == "D",
                                           "attempt": 0, "trace": [], "prompt_tokens": 0, "completion_tokens": 0})
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        result = {"report": {"summary": "", "claims": [], "evidence": [], "metrics": {}}, "trace": [], "prompt_tokens": 0, "completion_tokens": 0}
    latency = _ms(t0)
    payload = {
        "query": query, "condition": condition, "intent": result.get("intent"), "mentions": result.get("mentions", []),
        "report": result["report"], "trace": result.get("trace", []), "latency_ms": latency,
        "prompt_tokens": result.get("prompt_tokens", 0), "completion_tokens": result.get("completion_tokens", 0),
        "llm_provider": llm.provider(), "llm_model": llm.model_name(), "error": error,
        "attempts": result.get("attempt", 1),
    }
    if persist:
        payload["run_id"] = save_run(payload, eval_run_id=eval_run_id)
    return payload
