from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Literal

from pydantic import BaseModel, Field

from .config import settings


ChunkStrategy = Literal["fixed", "structured"]


@dataclass(slots=True)
class Document:
    source: str
    title: str
    text: str
    kind: str


@dataclass(slots=True)
class ChunkMetadata:
    source: str
    title: str
    section: str
    chunk_id: str
    strategy: ChunkStrategy
    root_document_id: str | None = None
    parent_id: str | None = None
    node_id: str | None = None
    node_kind: str | None = None
    section_index: int | None = None
    chunk_index: int | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(slots=True)
class Chunk:
    text: str
    metadata: ChunkMetadata

    def to_dict(self) -> dict:
        data = self.metadata.to_dict()
        data["text"] = self.text
        return data


@dataclass(slots=True)
class SearchResult:
    text: str
    score: float
    source: str
    title: str
    section: str
    chunk_id: str
    strategy: ChunkStrategy
    root_document_id: str | None = None
    parent_id: str | None = None
    node_id: str | None = None
    node_kind: str | None = None
    matched_chunk_id: str | None = None
    matched_chunk_text: str | None = None
    expansion_mode: str | None = None


class BuildIndexRequest(BaseModel):
    strategy: ChunkStrategy
    chunk_size: int | None = Field(default=None, ge=64, le=20000)
    overlap: int | None = Field(default=None, ge=0, le=5000)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=settings.retrieval_top_k_after_filter, ge=1, le=50)
    strategy: ChunkStrategy | None = None
    debug: bool = False
    use_query_rewrite: bool | None = None
    use_relevance_filter: bool | None = None
    top_k_before_filter: int | None = Field(default=None, ge=1, le=100)
    top_k_after_filter: int | None = Field(default=None, ge=1, le=100)
    similarity_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
