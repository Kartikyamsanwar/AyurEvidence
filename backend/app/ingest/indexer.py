"""Pushes PostgreSQL evidence into Qdrant (vectors) and Neo4j (Evidence-[:ABOUT]->entity links).

Works in small committed batches so a bulk import of tens of thousands of passages runs in bounded memory on a
CPU-only 8 GB laptop and can be interrupted and resumed (each batch is marked `embedded` as soon as it is upserted).
"""

import time
from collections import defaultdict

from sqlalchemy import func, select

from app.config import get_settings
from app.db import neo4j_store, qdrant_store
from app.db.models import EvidenceItem, Passage, Source
from app.db.postgres import session_scope
from app.services.terminology import terminology

# Request-time callers (live openFDA / PubMed fetches) index only the newest passages, so a bulk-import backlog
# left un-indexed can never stall a user query; run `python -m scripts.index_pending` for the backlog.
LIVE_INDEX_LIMIT = 200


def _index_batch(s, passages: list[Passage], term) -> int:
    ev_by_passage: dict[str, list[EvidenceItem]] = defaultdict(list)
    for ev in s.scalars(select(EvidenceItem).where(EvidenceItem.passage_id.in_([p.id for p in passages]))):
        ev_by_passage[ev.passage_id].append(ev)
    sources = {src.id: src for src in s.scalars(select(Source).where(Source.id.in_({p.source_id for p in passages})))}

    rows, graph_rows = [], []
    for p in passages:
        src = sources[p.source_id]
        evs = ev_by_passage.get(p.id, [])
        entity_ids = {m.entity_id for m in term.extract(p.text, literature=src.source_type != "medlineplus")}
        for ev in evs:
            entity_ids.update(x for x in (ev.treatment_entity_id, ev.condition_entity_id) if x)
        rows.append(
            {
                "id": p.id,
                "text": p.text,
                "payload": {
                    "source_id": src.id,
                    "source_type": src.source_type,
                    "system": evs[0].system if evs else src.system,
                    "evidence_type": evs[0].evidence_type if evs else None,
                    "evidence_ids": [e.evidence_id for e in evs],
                    "entity_ids": sorted(entity_ids),
                    "title": src.title,
                    "section": p.section,
                },
            }
        )
        for ev in evs:
            graph_rows.append(
                {"evidence_id": ev.evidence_id, "evidence_type": ev.evidence_type, "system": ev.system,
                 "entity_ids": sorted(entity_ids)}
            )
    qdrant_store.upsert_passages(rows)
    if graph_rows:
        neo4j_store.upsert_evidence_links(graph_rows)
    for p in passages:
        p.embedded = True
    return len(rows)


def index_pending(log=print, *, batch_size: int | None = None, limit: int | None = None,
                  source_ids: list[int] | None = None) -> int:
    """Embed passages not yet in Qdrant (newest sources first), with the payload filters used by the agents.

    Returns the number of passages indexed. `limit` caps this call; `source_ids` restricts it to given sources.
    """
    batch_size = batch_size or get_settings().index_batch_size
    where = [Passage.embedded.is_(False)]
    if source_ids is not None:
        where.append(Passage.source_id.in_(source_ids))
    with session_scope() as s:
        pending = s.scalar(select(func.count()).select_from(Passage).where(*where))
    if limit:
        pending = min(pending, limit)
    if not pending:
        return 0
    term = terminology()
    term.ensure_current()
    log(f"  embedding {pending} passages into Qdrant in batches of {batch_size} …")
    done, t0 = 0, time.perf_counter()
    while done < pending:
        tb = time.perf_counter()
        with session_scope() as s:
            passages = s.scalars(
                select(Passage).where(*where).order_by(Passage.source_id.desc())
                .limit(min(batch_size, pending - done))
            ).all()
            if not passages:
                break
            n = _index_batch(s, passages, term)
            done += n
        now = time.perf_counter()
        rate, batch_rate = done / max(now - t0, 1e-6), n / max(now - tb, 1e-6)
        eta = (pending - done) / batch_rate if batch_rate else 0
        log(f"    indexed {done}/{pending} passages · batch {batch_rate:.1f}/s · overall {rate:.1f}/s · "
            f"ETA {eta / 60:.1f} min")
    return done
