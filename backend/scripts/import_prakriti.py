"""Import a real Prakriti questionnaire CSV (e.g. Prakriti200) into PostgreSQL.

    python -m scripts.import_prakriti data/raw/prakriti200.csv --dataset prakriti200 --label-column dosha [--id-column id]
"""

import argparse

from app.analysis.prakriti import import_csv
from app.db.postgres import init_schema

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--label-column", required=True)
    ap.add_argument("--id-column")
    a = ap.parse_args()
    init_schema()
    print(f"imported {import_csv(a.csv, a.dataset, a.label_column, a.id_column)} records into dataset '{a.dataset}'")
