"""Embed every passage that is not yet in Qdrant (e.g. after `bulk_pubmed --no-index`). Safe to interrupt and rerun.

    python -m scripts.index_pending [--batch-size 128] [--limit N]
"""

import argparse

from app.db import qdrant_store
from app.ingest.indexer import index_pending

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    qdrant_store.ensure_collection()
    n = index_pending(batch_size=args.batch_size, limit=args.limit)
    print(f"indexed {n} passages (Qdrant total {qdrant_store.count()})")
