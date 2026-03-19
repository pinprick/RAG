from __future__ import annotations

import logging

from fastapi import FastAPI, HTTPException

from .chunking import get_chunker
from .comparison import chunk_stats, compare_retrieval_modes, summarize_strategy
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

    chunker = get_chunker(request.strategy)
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
        response = run_retrieval(request.query, request.top_k, request.strategy)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except EmbeddingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    payload = {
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
        ]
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
