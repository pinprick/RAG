from __future__ import annotations

import logging
import re
from dataclasses import asdict, dataclass

from .chunking import split_document_sections
from .config import settings
from .embeddings import OllamaEmbeddingClient
from .index_store import IndexStore
from .loaders import load_documents
from .models import Chunk, Document, SearchResult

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
    root_document_id: str | None = None
    parent_id: str | None = None
    node_kind: str | None = None
    matched_chunk_id: str | None = None
    expansion_mode: str | None = None


@dataclass(slots=True)
class StructuredExpansion:
    expanded_text: str
    expansion_mode: str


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
    if target_strategy == "structured":
        final_results = _expand_structured_results(final_results, chunks)
        final_results = final_results[: retrieval_config.top_k_after_filter]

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


def _expand_structured_results(results: list[SearchResult], chunks: list[Chunk]) -> list[SearchResult]:
    if not results:
        return results

    documents_by_source = {document.source: document for document in load_documents()}
    deduped_results: list[SearchResult] = []
    seen_contexts: set[tuple[str, str, str]] = set()

    for result in results:
        expanded = _expand_structured_result(result, documents_by_source, chunks)
        dedupe_key = (
            expanded.root_document_id or expanded.source,
            expanded.parent_id or expanded.section,
            expanded.text,
        )
        if dedupe_key in seen_contexts:
            continue
        seen_contexts.add(dedupe_key)
        deduped_results.append(expanded)

    return deduped_results


def _expand_structured_result(
    result: SearchResult,
    documents_by_source: dict[str, Document],
    chunks: list[Chunk],
) -> SearchResult:
    document = documents_by_source.get(result.source)
    if document is None:
        return result

    sections = split_document_sections(document)
    section_index = _parse_section_index(result.chunk_id)
    if section_index is None or section_index >= len(sections):
        return result

    section_title, section_text = sections[section_index]
    expansion = _expand_structured_context(
        result=result,
        document=document,
        section_title=section_title,
        section_text=section_text,
        chunks=chunks,
    )

    return SearchResult(
        text=expansion.expanded_text,
        score=result.score,
        source=result.source,
        title=result.title,
        section=section_title,
        chunk_id=result.chunk_id,
        strategy=result.strategy,
        root_document_id=result.root_document_id,
        parent_id=result.parent_id,
        node_id=result.node_id,
        node_kind=result.node_kind,
        matched_chunk_id=result.matched_chunk_id or result.chunk_id,
        matched_chunk_text=result.matched_chunk_text or result.text,
        expansion_mode=expansion.expansion_mode,
    )


def _expand_structured_context(
    result: SearchResult,
    document: Document,
    section_title: str,
    section_text: str,
    chunks: list[Chunk],
) -> StructuredExpansion:
    document_text = document.text.strip()
    section_text = section_text.strip()
    if document_text and len(document_text) <= settings.max_structured_section_chars:
        return StructuredExpansion(expanded_text=document_text, expansion_mode="whole_document")

    if section_text and len(section_text) <= settings.max_structured_section_chars:
        return StructuredExpansion(expanded_text=section_text, expansion_mode="whole_section")

    local_window = _expand_large_section_window(result, chunks)
    if local_window:
        return StructuredExpansion(expanded_text=local_window, expansion_mode="local_window")

    return StructuredExpansion(expanded_text=result.text, expansion_mode="matched_chunk")


def _expand_large_section_window(result: SearchResult, chunks: list[Chunk]) -> str:
    target_source = result.source
    target_parent = result.parent_id
    target_root = result.root_document_id
    target_section = result.section
    target_chunk_id = result.matched_chunk_id or result.chunk_id

    section_chunks = [
        chunk
        for chunk in chunks
        if chunk.metadata.strategy == "structured"
        and chunk.metadata.source == target_source
        and chunk.metadata.root_document_id == target_root
        and chunk.metadata.parent_id == target_parent
        and chunk.metadata.section == target_section
    ]
    if not section_chunks:
        return ""

    section_chunks.sort(key=lambda item: (item.metadata.chunk_index or 0, item.metadata.chunk_id))
    match_index = next(
        (
            index
            for index, chunk in enumerate(section_chunks)
            if chunk.metadata.chunk_id == target_chunk_id
        ),
        None,
    )
    if match_index is None:
        return ""

    window_radius = max(0, settings.structured_expansion_window)
    start = max(0, match_index - window_radius)
    end = min(len(section_chunks), match_index + window_radius + 1)
    window = [chunk.text.strip() for chunk in section_chunks[start:end] if chunk.text.strip()]
    return "\n\n".join(window)


def _parse_section_index(chunk_id: str) -> int | None:
    if ":" not in chunk_id:
        return None
    suffix = chunk_id.rsplit(":", 1)[-1]
    if "-" not in suffix:
        return None
    section_part = suffix.split("-", 1)[0]
    try:
        return int(section_part)
    except ValueError:
        return None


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
        root_document_id=result.root_document_id,
        parent_id=result.parent_id,
        node_kind=result.node_kind,
        matched_chunk_id=result.matched_chunk_id,
        expansion_mode=result.expansion_mode,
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
