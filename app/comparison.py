from __future__ import annotations

from statistics import mean

from .chunking import get_chunker
from .models import Chunk, ChunkStrategy, Document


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
