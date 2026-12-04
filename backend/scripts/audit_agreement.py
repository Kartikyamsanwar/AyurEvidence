"""Inter-annotator agreement and audit results from two completed labelling sheets.

    python -m scripts.audit_agreement ../docs/paper/audit
For every setting with both annotator files labelled, prints Cohen's kappa, the confusion between annotators, and
accuracy with Wilson 95% intervals for annotator A, annotator B and the adjudicated label. Rows where the annotators
disagree need an adjudicated label: add it in a column named 'adjudicated' in annotator A's file.
"""

import csv
import math
import sys
from collections import Counter
from pathlib import Path

LABELS = ("correct", "partial", "wrong")
LABEL_COL = "label (correct/partial/wrong)"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def norm(v: str | None) -> str | None:
    v = (v or "").strip().lower()
    return {"c": "correct", "p": "partial", "w": "wrong"}.get(v, v) or None


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in LABELS) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def report(name: str, labels: list[str]) -> None:
    n = len(labels)
    c = Counter(labels)
    for title, k in (("fully correct", c["correct"]), ("correct or partial", c["correct"] + c["partial"]),
                     ("wrong", c["wrong"])):
        lo, hi = wilson(k, n)
        print(f"    {name:<12} {title:<19} {k:>3}/{n} = {k / n:6.1%}  (95% CI {lo:.0%}-{hi:.0%})")


def main(folder: str) -> None:
    root = Path(folder)
    for fa in sorted(root.glob("audit_*_annotator_A.csv")):
        setting = fa.name[len("audit_"):-len("_annotator_A.csv")]
        fb = fa.with_name(fa.name.replace("_annotator_A", "_annotator_B"))
        if not fb.exists():
            print(f"{setting}: annotator B file missing")
            continue
        ra, rb = read(fa), read(fb)
        rows = [(x, y) for x, y in zip(ra, rb) if norm(x.get(LABEL_COL)) in LABELS and norm(y.get(LABEL_COL)) in LABELS]
        if len(rows) < len(ra):
            print(f"{setting}: {len(ra) - len(rows)} of {len(ra)} rows not labelled by both annotators yet")
        if not rows:
            continue
        a = [norm(x[LABEL_COL]) for x, _ in rows]
        b = [norm(y[LABEL_COL]) for _, y in rows]
        print(f"\n{setting}: {len(rows)} claims, raw agreement {sum(x == y for x, y in zip(a, b)) / len(a):.0%}, "
              f"Cohen's kappa {kappa(a, b):.2f}")
        print("    confusion (A rows x B cols): " + "  ".join(
            f"{la[0]}:{[sum(1 for x, y in zip(a, b) if x == la and y == lb) for lb in LABELS]}" for la in LABELS))
        report("annotator A", a)
        report("annotator B", b)
        adj = [norm(x.get("adjudicated")) or (xa if xa == xb else None)
               for (x, _), xa, xb in zip(rows, a, b)]
        missing = sum(v is None for v in adj)
        if missing:
            print(f"    adjudicated: {missing} disagreements still need an 'adjudicated' label in annotator A's file")
        else:
            report("adjudicated", adj)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../docs/paper/audit")
