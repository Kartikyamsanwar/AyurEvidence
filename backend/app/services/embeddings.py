"""BGE embeddings + cross-encoder reranking via fastembed (ONNX on CPU, no torch needed)."""

from functools import lru_cache

from app.config import BACKEND_DIR, get_settings

CACHE_DIR = BACKEND_DIR / ".cache" / "fastembed"

# bge-* models expect this prefix on queries (not on passages)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache
def _embedder():
    from fastembed import TextEmbedding

    return TextEmbedding(model_name=get_settings().embed_model, cache_dir=str(CACHE_DIR))


@lru_cache
def _reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(model_name=get_settings().rerank_model, cache_dir=str(CACHE_DIR))


def embedding_dim() -> int:
    return len(embed_passages(["dimension probe"])[0])


def embed_passages(texts: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _embedder().embed(texts, batch_size=get_settings().embed_batch_size)]


def embed_query(text: str) -> list[float]:
    prefix = BGE_QUERY_PREFIX if "bge" in get_settings().embed_model.lower() else ""
    return next(iter(_embedder().embed([prefix + text]))).tolist()


def rerank(query: str, documents: list[str]) -> list[float]:
    """Raw cross-encoder relevance logits, one per document (higher = more relevant)."""
    if not documents:
        return []
    return [float(s) for s in _reranker().rerank(query, documents)]
