from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import faiss
import numpy as np

from .config import settings
from .models import Chunk, ChunkMetadata, SearchResult


class IndexStore:
    def build_index(self, embeddings: list[list[float]]) -> faiss.IndexFlatIP:
        if not embeddings:
            raise ValueError("Cannot build an index without embeddings")
        vectors = self._normalize_vectors(np.array(embeddings, dtype="float32"))
        dimension = vectors.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(vectors)
        return index

    def save(self, strategy: str, index: faiss.IndexFlatIP, chunks: list[Chunk]) -> None:
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(index, str(settings.index_file(strategy)))
        metadata_payload = [chunk.to_dict() for chunk in chunks]
        settings.metadata_file(strategy).write_text(
            json.dumps(metadata_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, strategy: str) -> tuple[faiss.IndexFlatIP, list[Chunk]]:
        index_path = settings.index_file(strategy)
        metadata_path = settings.metadata_file(strategy)
        if not index_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                f"Index for strategy '{strategy}' was not found. Build it first."
            )

        index = faiss.read_index(str(index_path))
        raw_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        chunks = [
            Chunk(
                text=item["text"],
                metadata=ChunkMetadata(
                    source=item["source"],
                    title=item["title"],
                    section=item["section"],
                    chunk_id=item["chunk_id"],
                    strategy=item["strategy"],
                    root_document_id=item.get("root_document_id"),
                    parent_id=item.get("parent_id"),
                    node_id=item.get("node_id"),
                    node_kind=item.get("node_kind"),
                    section_index=item.get("section_index"),
                    chunk_index=item.get("chunk_index"),
                ),
            )
            for item in raw_metadata
        ]
        return index, chunks

    def search(
        self,
        index: faiss.IndexFlatIP,
        chunks: list[Chunk],
        query_embedding: list[float],
        top_k: int,
    ) -> list[SearchResult]:
        if not chunks:
            return []
        query = self._normalize_vectors(np.array([query_embedding], dtype="float32"))
        scores, indices = index.search(query, min(top_k, len(chunks)))
        results: list[SearchResult] = []
        for score, item_index in zip(scores[0], indices[0]):
            if item_index < 0:
                continue
            chunk = chunks[item_index]
            results.append(
                SearchResult(
                    text=chunk.text,
                    score=float(score),
                    source=chunk.metadata.source,
                    title=chunk.metadata.title,
                    section=chunk.metadata.section,
                    chunk_id=chunk.metadata.chunk_id,
                    strategy=chunk.metadata.strategy,
                    root_document_id=chunk.metadata.root_document_id,
                    parent_id=chunk.metadata.parent_id,
                    node_id=chunk.metadata.node_id,
                    node_kind=chunk.metadata.node_kind,
                    matched_chunk_id=chunk.metadata.chunk_id,
                    matched_chunk_text=chunk.text,
                )
            )
        return results

    def _normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        faiss.normalize_L2(vectors)
        return vectors
