"""Bulk-import PubMed abstracts as PM-<pmid> evidence (resumable: PMIDs already stored are skipped).

    python -m scripts.bulk_pubmed --preset ayurveda herbs herbal_rct --cap 2000 --cap-per-query 400
    python -m scripts.bulk_pubmed --preset ayurveda                       # everything (~7.4k abstracts)
    python -m scripts.bulk_pubmed --query "Withania somnifera[tiab] AND sleep[tiab]" --treatment Ashwagandha
    python -m scripts.bulk_pubmed --preset herbs --no-index               # fetch now, embed later (scripts.index_pending)
    python -m scripts.bulk_pubmed --reclassify                            # re-derive evidence levels of stored items

Set NCBI_API_KEY (and NCBI_EMAIL) in .env to go from 3 to 10 requests per second.
"""

import argparse
import time

from sqlalchemy import func, select

from app.db import qdrant_store
from app.db.models import Entity
from app.db.postgres import session_scope
from app.ingest.indexer import index_pending
from app.ingest.pubmed_bulk import BulkImporter, Job, preset_jobs, reclassify, slug_label, update_studied_for

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", nargs="*", default=[], help="ayurveda | herbs | herbal_rct")
    ap.add_argument("--query", help="custom PubMed query (english[la] AND hasabstract are appended)")
    ap.add_argument("--treatment", help="treatment for --query (else mapped per record with the terminology)")
    ap.add_argument("--system", default="ayurveda", choices=["ayurveda", "modern"])
    ap.add_argument("--cap", type=int, default=None, help="max new records in this run (all queries)")
    ap.add_argument("--cap-per-query", type=int, default=None, help="max PMIDs considered per query (newest first)")
    ap.add_argument("--no-index", action="store_true", help="skip Qdrant embedding (run scripts.index_pending later)")
    ap.add_argument("--reclassify", action="store_true", help="re-derive evidence type/level of stored PubMed items")
    args = ap.parse_args()
    t0 = time.time()
    if args.reclassify:
        reclassify()
        update_studied_for()
        if not (args.preset or args.query):
            raise SystemExit(0)

    jobs = preset_jobs(args.preset)
    if args.query:
        eid = None
        if args.treatment:
            with session_scope() as s:
                eid = s.scalar(select(Entity.id).where(func.lower(Entity.canonical_name) == args.treatment.lower()))
        jobs.append(Job(label=f"query:{slug_label(args.query)}", query=f"({args.query})", system=args.system,
                        treatment=args.treatment, treatment_eid=eid, terms=[args.treatment] if args.treatment else [],
                        fallback_unspecified=False))
    if not jobs:
        ap.error("give --preset and/or --query")

    res = BulkImporter().run(jobs, cap=args.cap, cap_per_query=args.cap_per_query)
    print(f"added {res['added']} PubMed evidence items in {time.time() - t0:.0f}s")
    if not args.no_index:
        qdrant_store.ensure_collection()
        n = index_pending()
        print(f"indexed {n} passages (Qdrant total {qdrant_store.count()})")
    update_studied_for()
    print(f"done in {time.time() - t0:.0f}s")
