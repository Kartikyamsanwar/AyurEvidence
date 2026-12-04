"""Runs the evaluation question set through conditions A–D and stores results in PostgreSQL."""

from datetime import datetime, timezone

from sqlalchemy import select

from app.agents.pipeline import run_query
from app.db.models import EvalQuestion, EvalResult, EvalRun
from app.db.postgres import session_scope
from app.evaluation.metrics import aggregate, evaluate
from app.services import llm


def run_evaluation(condition: str, *, limit: int | None = None, judge_llm: bool = False, dataset: str = "project",
                   per_type: int | None = None, log=print) -> int:
    """`dataset`: project (questions drafted from our corpus) | medquad | pubmedqa (imported public QA sets).

    `per_type` takes the first N questions of each query type (by id): a fixed, stratified subset for runs that a
    rate-limited LLM tier cannot afford on the full set.
    """
    condition = condition.upper()
    with session_scope() as s:
        stmt = select(EvalQuestion).where(EvalQuestion.dataset == dataset).order_by(EvalQuestion.id)
        if dataset != "project":  # imported sets: only questions that ship a reference answer
            stmt = stmt.where(EvalQuestion.annotation_status == "dataset_gold")
        qs = s.scalars(stmt.limit(limit) if limit else stmt).all()
        if per_type:
            seen: dict[str, int] = {}
            subset = []
            for q in qs:
                seen[q.query_type] = seen.get(q.query_type, 0) + 1
                if seen[q.query_type] <= per_type:
                    subset.append(q)
            qs = subset
        er = EvalRun(condition=condition, llm_provider=llm.provider(), llm_model=llm.model_name(),
                     config={"limit": limit, "per_type": per_type, "judge": "llm" if judge_llm else "heuristic",
                             "n_questions": len(qs), "dataset": dataset, "question_ids": [q.id for q in qs],
                             "verifier_model": llm.verifier_model_name()})
        s.add(er)
        s.flush()
        eval_run_id = er.id
    rows = []
    for i, q in enumerate(qs, 1):
        payload = run_query(q.question, condition, eval_run_id=eval_run_id)
        m = evaluate(q, payload, judge_llm=judge_llm)
        rows.append(m)
        with session_scope() as s:
            s.add(EvalResult(eval_run_id=eval_run_id, question_id=q.id, run_id=payload.get("run_id"), metrics=m))
        log(f"  [{condition}] {i}/{len(qs)} support={m['claim_support_rate']} cbu={m['correct_but_ungrounded_rate']} q={q.question[:60]}")
    with session_scope() as s:
        er = s.get(EvalRun, eval_run_id)
        er.summary = aggregate(rows)
        er.status = "completed"
        er.finished_at = datetime.now(timezone.utc)
    return eval_run_id
