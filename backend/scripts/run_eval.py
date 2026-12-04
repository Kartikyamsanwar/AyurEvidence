"""Run the evaluation set through one or more conditions.

    python -m scripts.run_eval --conditions A B C D --limit 10
    python -m scripts.run_eval --conditions D --dataset pubmedqa --limit 50     # imported public QA set
"""

import argparse
import json

from app.db.models import EvalRun
from app.db.postgres import session_scope
from app.evaluation.runner import run_evaluation

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["B", "C", "D"])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dataset", default="project", help="project | medquad | pubmedqa")
    ap.add_argument("--per-type", type=int, default=None, help="first N questions of each query type (stratified subset)")
    ap.add_argument("--judge-llm", action="store_true", help="use the LLM as post-hoc judge (set a different model than the verifier)")
    args = ap.parse_args()
    for c in args.conditions:
        rid = run_evaluation(c, limit=args.limit, judge_llm=args.judge_llm, dataset=args.dataset, per_type=args.per_type)
        with session_scope() as s:
            print(c, json.dumps(s.get(EvalRun, rid).summary, indent=2))
