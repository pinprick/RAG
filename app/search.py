from __future__ import annotations

from .config import settings
from .embeddings import OllamaEmbeddingClient
from .index_store import IndexStore
from .models import SearchResult


def search_index(query: str, top_k: int, strategy: str | None = None) -> list[SearchResult]:
    target_strategy = strategy or _detect_latest_strategy()
    store = IndexStore()
    index, chunks = store.load(target_strategy)
    client = OllamaEmbeddingClient()
    query_embedding = client.embed_query(query)
    return store.search(index=index, chunks=chunks, query_embedding=query_embedding, top_k=top_k)


def _detect_latest_strategy() -> str:
    for candidate in ("structured", "fixed"):
        if settings.index_file(candidate).exists() and settings.metadata_file(candidate).exists():
            return candidate
    raise FileNotFoundError("No saved index found. Build an index first.")
