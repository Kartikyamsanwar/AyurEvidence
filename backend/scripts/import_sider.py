"""Import SIDER 4.1 side effects for the drugs held in the terminology (safety_signals + Neo4j). CC BY-SA 4.0.

    python -m scripts.import_sider [--force]
"""

import argparse
import json
import time

from app.db import qdrant_store
from app.ingest.indexer import index_pending
from app.ingest.sider import import_sider

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="re-import drugs that already have SIDER rows")
    args = ap.parse_args()
    t0 = time.time()
    print(json.dumps(import_sider(force=args.force), indent=2))
    qdrant_store.ensure_collection()
    print(f"indexed {index_pending()} passages")
    print(f"done in {time.time() - t0:.0f}s")
