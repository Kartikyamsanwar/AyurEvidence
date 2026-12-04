"""Persists every pipeline run (trace, retrieved evidence, claims, verdicts) to PostgreSQL."""

from sqlalchemy import select

from app.db.models import AgentRun, AgentStep, Claim, ClaimVerdict, EvidenceItem, RunEvidence
from app.db.postgres import session_scope


def save_run(payload: dict, eval_run_id: int | None = None) -> str:
    report = payload["report"]
    with session_scope() as s:
        run = AgentRun(
            query_text=payload["query"], condition=payload["condition"], intent=payload.get("intent"),
            entities={"mentions": payload.get("mentions", [])}, status="error" if payload.get("error") else "completed",
            report=_jsonable(report), llm_provider=payload.get("llm_provider"), llm_model=payload.get("llm_model"),
            prompt_tokens=payload.get("prompt_tokens", 0), completion_tokens=payload.get("completion_tokens", 0),
            latency_ms=payload.get("latency_ms", 0), retries=max(0, (report.get("metrics", {}).get("attempts") or 1) - 1),
            error=payload.get("error"), eval_run_id=eval_run_id,
        )
        s.add(run)
        s.flush()
        for i, st in enumerate(payload.get("trace", [])):
            s.add(AgentStep(run_id=run.id, step_order=i, agent=st.get("agent", "?"), summary=st.get("summary"),
                            output=_jsonable(st.get("output", {})), latency_ms=st.get("latency_ms", 0), tokens=st.get("tokens", 0)))
        known = set(s.scalars(select(EvidenceItem.evidence_id).where(
            EvidenceItem.evidence_id.in_([e["evidence_id"] for e in report.get("evidence", [])]))).all())
        for e in report.get("evidence", []):
            if e["evidence_id"] in known:
                s.add(RunEvidence(run_id=run.id, evidence_id=e["evidence_id"], rank=e.get("rank") or 0,
                                  retrieved_by=e.get("retrieved_by") or "?", retrieval_score=e.get("retrieval_score"),
                                  rerank_score=e.get("rerank_score"), safety_flag=bool(e.get("safety_flag"))))
        attempts = [(h["attempt"], h["draft"]["claims"], h.get("verdicts", [])) for h in report.get("history", [])]
        final_attempt = report.get("metrics", {}).get("attempts", 1)
        attempts.append((final_attempt, report.get("claims", []), [c.get("verification") for c in report.get("claims", [])]))
        for attempt, claims, verdicts in attempts:
            for j, c in enumerate(claims):
                claim = Claim(run_id=run.id, attempt=attempt, claim_order=j, section=c.get("section"), text=c["text"],
                              label=c.get("label"), cited_evidence_ids=c.get("evidence_ids", []), is_final=attempt == final_attempt)
                s.add(claim)
                s.flush()
                v = verdicts[j] if j < len(verdicts) else None
                if v:
                    s.add(ClaimVerdict(claim_id=claim.id, verdict=v["verdict"], failure_type=v.get("failure_type"),
                                       support_score=v.get("support_score"), rationale=v.get("rationale"),
                                       verifier=("post-hoc " if v.get("post_hoc") else "") + str(v.get("verifier", "?"))))
        return run.id


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, float) and obj != obj:  # NaN
        return None
    return obj
