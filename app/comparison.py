from __future__ import annotations

from statistics import mean

from .chunking import get_chunker
from .config import settings
from .models import Chunk, ChunkStrategy, Document
from .search import RetrievalConfig, default_retrieval_config, run_retrieval


def summarize_strategy(documents: list[Document], strategy: ChunkStrategy) -> dict:
    chunker = get_chunker(strategy)
    chunks = chunker.chunk_documents(documents)
    return chunk_stats(documents, chunks)


def chunk_stats(documents: list[Document], chunks: list[Chunk]) -> dict:
    chunk_lengths = [len(chunk.text) for chunk in chunks]
    word_counts = [len(chunk.text.split()) for chunk in chunks]

    if not chunk_lengths:
        return {
            "docs_count": len(documents),
            "chunks_count": 0,
            "avg_chunk_chars": 0,
            "min_chunk_chars": 0,
            "max_chunk_chars": 0,
            "avg_chunk_words": 0,
        }

    return {
        "docs_count": len(documents),
        "chunks_count": len(chunks),
        "avg_chunk_chars": round(mean(chunk_lengths), 2),
        "min_chunk_chars": min(chunk_lengths),
        "max_chunk_chars": max(chunk_lengths),
        "avg_chunk_words": round(mean(word_counts), 2),
    }


def compare_retrieval_modes(query: str, top_k: int, strategy: ChunkStrategy | None = None) -> dict:
    baseline_config = RetrievalConfig(
        top_k_before_filter=top_k,
        top_k_after_filter=top_k,
        similarity_threshold=settings.retrieval_similarity_threshold,
        use_query_rewrite=False,
        use_relevance_filter=False,
    )
    filter_only_config = RetrievalConfig(
        top_k_before_filter=max(top_k, settings.retrieval_top_k_before_filter),
        top_k_after_filter=top_k,
        similarity_threshold=settings.retrieval_similarity_threshold,
        use_query_rewrite=False,
        use_relevance_filter=True,
    )
    rewrite_and_filter_config = default_retrieval_config(top_k)

    return {
        "query": query,
        "strategy": strategy,
        "modes": {
            "baseline": _serialize_retrieval_mode(query, top_k, strategy, baseline_config),
            "filter_only": _serialize_retrieval_mode(query, top_k, strategy, filter_only_config),
            "rewrite_and_filter": _serialize_retrieval_mode(
                query, top_k, strategy, rewrite_and_filter_config
            ),
        },
    }


def _serialize_retrieval_mode(
    query: str,
    top_k: int,
    strategy: ChunkStrategy | None,
    retrieval_config: RetrievalConfig,
) -> dict:
    response = run_retrieval(
        query=query,
        top_k=top_k,
        strategy=strategy,
        retrieval_config=retrieval_config,
    )
    return {
        "debug": response.debug,
        "results": [
            {
                "text": result.text,
                "score": result.score,
                "source": result.source,
                "title": result.title,
                "section": result.section,
                "chunk_id": result.chunk_id,
                "strategy": result.strategy,
            }
            for result in response.results
        ],
    }
