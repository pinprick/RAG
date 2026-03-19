from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass

from .config import settings
from .embeddings import OllamaEmbeddingClient
from .index_store import IndexStore
from .models import SearchResult

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class RetrievalConfig:
    top_k_before_filter: int
    top_k_after_filter: int
    similarity_threshold: float
    use_query_rewrite: bool
    use_relevance_filter: bool


@dataclass(slots=True)
class RetrievalCandidate:
    rank: int
    score: float
    source: str
    title: str
    section: str
    chunk_id: str
    strategy: str
    text_preview: str


@dataclass(slots=True)
class RetrievalResponse:
    results: list[SearchResult]
    debug: dict


def default_retrieval_config(top_k: int) -> RetrievalConfig:
    top_k_after_filter = max(1, top_k)
    top_k_before_filter = max(top_k_after_filter, settings.retrieval_top_k_before_filter)
    return RetrievalConfig(
        top_k_before_filter=top_k_before_filter,
        top_k_after_filter=top_k_after_filter,
        similarity_threshold=settings.retrieval_similarity_threshold,
        use_query_rewrite=settings.retrieval_use_query_rewrite,
        use_relevance_filter=settings.retrieval_use_relevance_filter,
    )


def search_index(query: str, top_k: int, strategy: str | None = None) -> list[SearchResult]:
    response = run_retrieval(query=query, top_k=top_k, strategy=strategy)
    return response.results


def run_retrieval(
    query: str,
    top_k: int,
    strategy: str | None = None,
    retrieval_config: RetrievalConfig | None = None,
) -> RetrievalResponse:
    target_strategy = strategy or _detect_latest_strategy()
    retrieval_config = retrieval_config or default_retrieval_config(top_k)
    store = IndexStore()
    index, chunks = store.load(target_strategy)
    client = OllamaEmbeddingClient()
    rewritten_query = rewrite_query(query) if retrieval_config.use_query_rewrite else query.strip()
    effective_query = rewritten_query or query.strip()
    query_embedding = client.embed_query(effective_query)

    logger.info("Retrieval started for strategy=%s original_query=%r", target_strategy, query)
    logger.info("Query rewrite result: %r -> %r", query, effective_query)

    candidates = store.search(
        index=index,
        chunks=chunks,
        query_embedding=query_embedding,
        top_k=retrieval_config.top_k_before_filter,
    )
    candidate_debug = [_candidate_to_debug(rank, item) for rank, item in enumerate(candidates, start=1)]
    logger.info(
        "Candidate scores: %s",
        [
            {"chunk_id": candidate.chunk_id, "score": round(candidate.score, 4)}
            for candidate in candidates
        ],
    )

    filtered_out: list[SearchResult] = []
    kept = list(candidates)
    if retrieval_config.use_relevance_filter:
        kept = []
        for candidate in candidates:
            if candidate.score >= retrieval_config.similarity_threshold:
                kept.append(candidate)
            else:
                filtered_out.append(candidate)

    kept = sorted(kept, key=lambda item: item.score, reverse=True)
    final_results = kept[: retrieval_config.top_k_after_filter]

    logger.info(
        "Filtered out chunks: %s",
        [
            {"chunk_id": candidate.chunk_id, "score": round(candidate.score, 4)}
            for candidate in filtered_out
        ],
    )
    logger.info(
        "Remaining chunks after filter: %s",
        [
            {"chunk_id": candidate.chunk_id, "score": round(candidate.score, 4)}
            for candidate in kept
        ],
    )
    logger.info(
        "Final chunks: %s",
        [
            {"chunk_id": candidate.chunk_id, "score": round(candidate.score, 4)}
            for candidate in final_results
        ],
    )

    debug = {
        "original_query": query,
        "rewritten_query": effective_query,
        "strategy": target_strategy,
        "retrieval_config": asdict(retrieval_config),
        "candidate_count_before_filter": len(candidates),
        "candidate_scores": candidate_debug,
        "filtered_out": [_candidate_to_debug(rank, item) for rank, item in enumerate(filtered_out, start=1)],
        "remaining_after_filter": [_candidate_to_debug(rank, item) for rank, item in enumerate(kept, start=1)],
        "final_chunks": [_candidate_to_debug(rank, item) for rank, item in enumerate(final_results, start=1)],
    }

    return RetrievalResponse(results=final_results, debug=debug)


def _detect_latest_strategy() -> str:
    for candidate in ("structured", "fixed"):
        if settings.index_file(candidate).exists() and settings.metadata_file(candidate).exists():
            return candidate
    raise FileNotFoundError("No saved index found. Build an index first.")


def rewrite_query(query: str) -> str:
    cleaned = re.sub(r"\s+", " ", query).strip()
    if not cleaned:
        return query

    lowered = cleaned.lower()
    lowered = re.sub(r"[?!.:,;]+", " ", lowered)
    tokens = [
        token
        for token in lowered.split()
        if token not in _STOP_WORDS and len(token) > 1
    ]
    if not tokens:
        return cleaned
    deduped_tokens = list(dict.fromkeys(tokens))
    return " ".join(deduped_tokens)


def _candidate_to_debug(rank: int, result: SearchResult) -> dict:
    candidate = RetrievalCandidate(
        rank=rank,
        score=result.score,
        source=result.source,
        title=result.title,
        section=result.section,
        chunk_id=result.chunk_id,
        strategy=result.strategy,
        text_preview=result.text[:160],
    )
    return asdict(candidate)


_STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "does",
    "for",
    "from",
    "how",
    "i",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "what",
    "with",
}
