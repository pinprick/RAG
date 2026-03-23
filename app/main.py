from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from .chunking import get_chunker
from .comparison import chunk_stats, compare_retrieval_modes, make_retrieval_config, summarize_strategy
from .config import settings
from .embeddings import EmbeddingError, OllamaEmbeddingClient
from .index_store import IndexStore
from .loaders import load_documents
from .models import BuildIndexRequest, SearchRequest
from .search import run_retrieval

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

app = FastAPI(title="Minimal Local RAG Server", version="0.1.0")

EXAMPLE_QUERIES = [
    {
        "category": "normal",
        "query": "How does vector search work in this project?",
        "expected": "Relevant chunks should produce a grounded answer with sources and quotes.",
    },
    {
        "category": "normal",
        "query": "What is structured chunking?",
        "expected": "Should cite chunks describing the structured strategy and sections.",
    },
    {
        "category": "edge",
        "query": "How are retrieval results filtered before the final answer?",
        "expected": "May return a narrower answer if only part of the pipeline is present in the top chunks.",
    },
    {
        "category": "failure",
        "query": "What is the capital of Mars colony seven?",
        "expected": "Should return the insufficient-context fallback.",
    },
]


def _build_sources(results: list) -> list[dict]:
    seen: set[str] = set()
    sources: list[dict] = []
    for result in results:
        chunk_id = result.chunk_id.strip()
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        sources.append(
            {
                "source": result.source,
                "section": result.section,
                "chunk_id": chunk_id,
            }
        )
    return sources


def _build_quotes(results: list, max_quote_chars: int = 280) -> list[dict]:
    quotes: list[dict] = []
    for result in results:
        chunk_id = result.chunk_id.strip()
        quote_source_text = (result.matched_chunk_text or result.text).strip()
        if not chunk_id or not quote_source_text:
            continue
        quote_text = quote_source_text[:max_quote_chars]
        if not quote_text:
            continue
        quotes.append(
            {
                "chunk_id": chunk_id,
                "text": quote_text,
            }
        )
    return quotes


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "documents_dir": str(settings.documents_dir),
        "index_dir": str(settings.index_dir),
        "embedding_model": settings.embedding_model,
    }


@app.post("/build-index")
def build_index(request: BuildIndexRequest) -> dict:
    documents = load_documents()
    if not documents:
        raise HTTPException(status_code=400, detail="No supported documents found in documents/")

    chunker = get_chunker(
        request.strategy,
        chunk_size=request.chunk_size,
        overlap=request.overlap,
    )
    chunks = chunker.chunk_documents(documents)
    if not chunks:
        raise HTTPException(status_code=400, detail="Documents were loaded, but no chunks were created")

    client = OllamaEmbeddingClient()
    store = IndexStore()

    try:
        embeddings = client.embed_texts([chunk.text for chunk in chunks])
        index = store.build_index(embeddings)
        store.save(request.strategy, index, chunks)
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "status": "ok",
        "strategy": request.strategy,
        "stats": chunk_stats(documents, chunks),
    }


@app.get("/compare")
def compare() -> dict:
    documents = load_documents()
    if not documents:
        raise HTTPException(status_code=400, detail="No supported documents found in documents/")
    return {
        "fixed": summarize_strategy(documents, "fixed"),
        "structured": summarize_strategy(documents, "structured"),
    }


@app.post("/search")
def search(request: SearchRequest) -> dict:
    try:
        retrieval_config = make_retrieval_config(
            top_k=request.top_k,
            top_k_before_filter=request.top_k_before_filter,
            top_k_after_filter=request.top_k_after_filter,
            similarity_threshold=request.similarity_threshold,
            use_query_rewrite=request.use_query_rewrite,
            use_relevance_filter=request.use_relevance_filter,
        )
        response = run_retrieval(
            request.query,
            request.top_k,
            request.strategy,
            retrieval_config=retrieval_config,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    best_score = response.results[0].score if response.results else 0.0
    insufficiency_threshold = (
        request.similarity_threshold
        if request.similarity_threshold is not None
        else settings.grounded_answer_threshold
    )
    is_insufficient_context = best_score < insufficiency_threshold
    sources = [] if is_insufficient_context else _build_sources(response.results)
    quotes = [] if is_insufficient_context else _build_quotes(response.results)
    payload = {
        "answer": "",
        "sources": sources,
        "quotes": quotes,
        "results": [
            {
                "text": result.text,
                "score": result.score,
                "source": result.source,
                "title": result.title,
                "section": result.section,
                "chunk_id": result.chunk_id,
                "strategy": result.strategy,
                "root_document_id": result.root_document_id,
                "parent_id": result.parent_id,
                "node_id": result.node_id,
                "node_kind": result.node_kind,
                "matched_chunk_id": result.matched_chunk_id,
                "matched_chunk_text": result.matched_chunk_text,
                "expansion_mode": result.expansion_mode,
            }
            for result in response.results
        ],
        "query": request.query,
        "rewritten_query": response.debug.get("rewritten_query"),
        "best_score": best_score,
        "is_insufficient_context": is_insufficient_context,
        "retrieval": {
            "top_k_before_filter": retrieval_config.top_k_before_filter,
            "top_k_after_filter": retrieval_config.top_k_after_filter,
            "similarity_threshold": retrieval_config.similarity_threshold,
            "rewrite_enabled": retrieval_config.use_query_rewrite,
            "filter_enabled": retrieval_config.use_relevance_filter,
            "retrieved_count_before_filter": response.debug.get("candidate_count_before_filter"),
            "retrieved_count_after_filter": len(response.results),
            "grounded_answer_threshold": settings.grounded_answer_threshold,
            "insufficiency_threshold": insufficiency_threshold,
            "best_score": best_score,
        },
    }
    if request.debug:
        payload["debug"] = response.debug
    return payload


@app.post("/compare-retrieval")
def compare_retrieval(request: SearchRequest) -> dict:
    try:
        return compare_retrieval_modes(
            query=request.query,
            top_k=request.top_k,
            strategy=request.strategy,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@app.get("/search-examples")
def search_examples() -> dict:
    return {"examples": EXAMPLE_QUERIES}
