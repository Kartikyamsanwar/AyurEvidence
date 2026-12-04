"""Import public QA evaluation sets into eval_questions (kept apart from the project set via `dataset`).

    python -m scripts.import_evalsets                        # MedQuAD (CC BY 4.0) + PubMedQA PQA-L (MIT)
    python -m scripts.import_evalsets --only pubmedqa
    python -m scripts.import_evalsets --medquad-subsets Herbs NIDDK --answered-only
"""

import argparse
import json

from app.ingest.evalsets import import_medquad, import_pubmedqa

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["medquad", "pubmedqa"])
    ap.add_argument("--medquad-subsets", nargs="*", help="substring of subset folder names, e.g. Herbs CancerGov")
    ap.add_argument("--answered-only", action="store_true", help="skip MedQuAD questions without a reference answer")
    args = ap.parse_args()
    if args.only != "pubmedqa":
        print(json.dumps(import_medquad(subsets=args.medquad_subsets, answered_only=args.answered_only), indent=2))
    if args.only != "medquad":
        print(json.dumps(import_pubmedqa(), indent=2))
