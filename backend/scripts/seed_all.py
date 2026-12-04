"""Create schemas in all three databases and load seed + PubMed + openFDA evidence.

    python -m scripts.seed_all                 # full seed (needs internet for PubMed/openFDA)
    python -m scripts.seed_all --offline       # only curated seed knowledge (no network)
    python -m scripts.seed_all --reset         # wipe Qdrant + Neo4j + PostgreSQL tables first
"""

import argparse
import time

from app.db import neo4j_store, qdrant_store
from app.db.postgres import Base, engine
from app.ingest.seed import Seeder

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--per-query", type=int, default=3, help="PubMed articles per query")
    args = ap.parse_args()
    t0 = time.time()
    if args.reset:
        from app.db import models  # noqa: F401

        print("resetting databases …")
        Base.metadata.drop_all(engine)
        qdrant_store.reset()
        neo4j_store.reset()
    Seeder(pubmed_per_query=args.per_query).run(skip_remote=args.offline)
    print(f"done in {time.time() - t0:.0f}s")
