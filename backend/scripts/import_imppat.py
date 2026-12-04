"""Import IMPPAT 2.0 plants, phytochemicals and therapeutic uses (PostgreSQL entities + Neo4j). CC BY-NC-ND 4.0.

    python -m scripts.import_imppat                    # all 4,154 plants
    python -m scripts.import_imppat --ayurveda-only    # the 1,328 plants IMPPAT lists under Ayurveda
"""

import argparse
import json
import time

from app.ingest.imppat import import_imppat

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ayurveda-only", action="store_true")
    ap.add_argument("--no-graph", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    print(json.dumps(import_imppat(ayurveda_only=args.ayurveda_only, graph=not args.no_graph), indent=2))
    print(f"done in {time.time() - t0:.0f}s")
