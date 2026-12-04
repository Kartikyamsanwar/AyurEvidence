"""Qdrant vector store: one point per passage (point id == passages.id)."""

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from app.config import get_settings
from app.services import embeddings


@lru_cache
def client() -> QdrantClient:
    return QdrantClient(url=get_settings().qdrant_url, timeout=30)


def collection() -> str:
    return get_settings().qdrant_collection


def ensure_collection() -> None:
    c = client()
    if c.collection_exists(collection()):
        return
    c.create_collection(
        collection_name=collection(),
        vectors_config=qm.VectorParams(size=embeddings.embedding_dim(), distance=qm.Distance.COSINE),
    )
    for field in ("system", "evidence_type", "source_type"):
        c.create_payload_index(collection(), field_name=field, field_schema=qm.PayloadSchemaType.KEYWORD)
    c.create_payload_index(collection(), field_name="entity_ids", field_schema=qm.PayloadSchemaType.INTEGER)


def upsert_passages(rows: list[dict]) -> int:
    """rows: {id, text, payload}. Embeds and upserts in batches."""
    if not rows:
        return 0
    c = client()
    for i in range(0, len(rows), 64):
        batch = rows[i : i + 64]
        vectors = embeddings.embed_passages([r["text"] for r in batch])
        c.upsert(
            collection_name=collection(),
            points=[
                qm.PointStruct(id=r["id"], vector=v, payload={**r["payload"], "text": r["text"]})
                for r, v in zip(batch, vectors)
            ],
        )
    return len(rows)


def search(query: str, *, system: str | None = None, evidence_types: list[str] | None = None,
           entity_ids: list[int] | None = None, limit: int = 20) -> list[dict]:
    must: list[qm.Condition] = []
    if system:
        must.append(qm.FieldCondition(key="system", match=qm.MatchValue(value=system)))
    if evidence_types:
        must.append(qm.FieldCondition(key="evidence_type", match=qm.MatchAny(any=evidence_types)))
    if entity_ids:
        must.append(qm.FieldCondition(key="entity_ids", match=qm.MatchAny(any=entity_ids)))
    hits = client().query_points(
        collection_name=collection(),
        query=embeddings.embed_query(query),
        query_filter=qm.Filter(must=must) if must else None,
        limit=limit,
        with_payload=True,
    ).points
    return [{"passage_id": str(h.id), "score": float(h.score), **(h.payload or {})} for h in hits]


def count() -> int:
    c = client()
    if not c.collection_exists(collection()):
        return 0
    return c.count(collection()).count


def reset() -> None:
    c = client()
    if c.collection_exists(collection()):
        c.delete_collection(collection())
