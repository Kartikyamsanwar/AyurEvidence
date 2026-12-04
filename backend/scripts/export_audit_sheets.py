"""Export blind labelling sheets for the human audit (two annotators, labelled independently).

Samples 60 final claims per setting (20 per question type) from stored evaluation runs and writes one CSV per
annotator per setting, with the question, the claim and the full text of each cited evidence item, and NO system
verdicts. Rows are shuffled with a fixed seed, so the two annotators see the same claims in the same order.

    python -m scripts.export_audit_sheets --out ../docs/paper/audit
        settings: ext57  = extractive pipeline, all 57 questions   (eval run 6 by default)
                  ext18  = extractive pipeline, the 18 LLM questions (same run, restricted)
                  llm18  = LLM pipeline + cross-model verifier      (eval run 8 by default)

Labels: correct = faithful to the cited source AND the source is about the asked treatment/condition/comparator;
partial = on topic but generic, overstated or off-target; wrong = otherwise.
"""

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

from sqlalchemy import select

from app.db.models import AgentRun, Claim, EvalQuestion, EvalResult, EvidenceItem
from app.db.postgres import session_scope

PER_TYPE = 20
TYPES = ("symptom", "comparative", "safety")
COLUMNS = ["row", "claim_id", "question_type", "question", "claim", "cited_ids", "cited_evidence_text",
           "label (correct/partial/wrong)", "notes"]


def final_claims(s, eval_run_id: int, question_ids: set[int] | None = None) -> list[dict]:
    rows = s.execute(
        select(Claim, AgentRun.query_text, EvalQuestion.query_type, EvalQuestion.id)
        .join(AgentRun, AgentRun.id == Claim.run_id)
        .join(EvalResult, EvalResult.run_id == AgentRun.id)
        .join(EvalQuestion, EvalQuestion.id == EvalResult.question_id)
        .where(AgentRun.eval_run_id == eval_run_id, Claim.is_final.is_(True))
    ).all()
    out = []
    for c, q, qtype, qid in rows:
        if question_ids is not None and qid not in question_ids:
            continue
        out.append({"claim_id": c.id, "question_type": qtype, "question": q, "claim": c.text,
                    "cited_ids": list(c.cited_evidence_ids or [])})
    return out


def evidence_text(s, ids: list[str]) -> str:
    parts = []
    for ev_id in ids:
        e = s.get(EvidenceItem, ev_id)
        if e is None:
            parts.append(f"[{ev_id}] (not found in the evidence table)")
            continue
        text = e.passage.text if e.passage else ""
        parts.append(f"[{ev_id}] {e.citation}\n{text}")
    return "\n\n".join(parts) or "(no citation)"


def sample(claims: list[dict], seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_type = defaultdict(list)
    for c in sorted(claims, key=lambda c: c["claim_id"]):
        by_type[c["question_type"]].append(c)
    picked = []
    for t in TYPES:
        pool = by_type.get(t, [])
        picked += rng.sample(pool, min(PER_TYPE, len(pool)))
    rng.shuffle(picked)
    return picked


def write_sheets(s, name: str, picked: list[dict], out: Path) -> None:
    for annotator in ("A", "B"):
        path = out / f"audit_{name}_annotator_{annotator}.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel reads UTF-8
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for i, c in enumerate(picked, 1):
                w.writerow([i, c["claim_id"], c["question_type"], c["question"], c["claim"], " ".join(c["cited_ids"]),
                            evidence_text(s, c["cited_ids"]), "", ""])
        print(f"wrote {path} ({len(picked)} claims)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../docs/paper/audit")
    ap.add_argument("--extractive-run", type=int, default=6)
    ap.add_argument("--llm-run", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with session_scope() as s:
        llm = final_claims(s, a.llm_run)
        llm_qids = {qid for (qid,) in s.execute(
            select(EvalResult.question_id).where(EvalResult.eval_run_id == a.llm_run))}
        settings = {
            "ext57": final_claims(s, a.extractive_run),
            "ext18": final_claims(s, a.extractive_run, llm_qids),
            "llm18": llm,
        }
        for name, claims in settings.items():
            write_sheets(s, name, sample(claims, a.seed), out)


if __name__ == "__main__":
    main()
