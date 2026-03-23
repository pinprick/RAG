from __future__ import annotations

import re
from abc import ABC, abstractmethod

from .config import settings
from .models import Chunk, ChunkMetadata, ChunkStrategy, Document

HEADING_PATTERN = re.compile(r"^(#{1,3})\s+(.*)$")


class BaseChunker(ABC):
    strategy: ChunkStrategy

    @abstractmethod
    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        raise NotImplementedError


class FixedSizeChunker(BaseChunker):
    strategy: ChunkStrategy = "fixed"

    def __init__(self, chunk_size: int | None = None, overlap: int | None = None) -> None:
        self.chunk_size = chunk_size or settings.fixed_chunk_size
        self.overlap = overlap or settings.fixed_chunk_overlap

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            parts = split_text_fixed(document.text, self.chunk_size, self.overlap)
            for index, text in enumerate(parts):
                chunk = Chunk(
                    text=text,
                    metadata=ChunkMetadata(
                        source=document.source,
                        title=document.title,
                        section="full_document",
                        chunk_id=f"{document.title}:{index}",
                        strategy=self.strategy,
                    ),
                )
                chunks.append(chunk)
        return chunks


class StructuredChunker(BaseChunker):
    strategy: ChunkStrategy = "structured"

    def __init__(self, max_section_chars: int | None = None, overlap: int | None = None) -> None:
        self.max_section_chars = max_section_chars or settings.max_structured_section_chars
        self.overlap = overlap or settings.fixed_chunk_overlap

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        chunks: list[Chunk] = []
        for document in documents:
            root_document_id = _root_document_id(document)
            sections = split_document_sections(document)
            for section_index, (section_name, section_text) in enumerate(sections):
                parent_id = _section_node_id(document, section_index)
                subchunks = split_text_fixed(section_text, self.max_section_chars, self.overlap)
                for sub_index, text in enumerate(subchunks):
                    suffix = f"{section_index}-{sub_index}"
                    chunks.append(
                        Chunk(
                            text=text,
                            metadata=ChunkMetadata(
                                source=document.source,
                                title=document.title,
                                section=section_name,
                                chunk_id=f"{document.title}:{suffix}",
                                strategy=self.strategy,
                                root_document_id=root_document_id,
                                parent_id=parent_id,
                                node_id=_chunk_node_id(document, section_index, sub_index),
                                node_kind="chunk",
                                section_index=section_index,
                                chunk_index=sub_index,
                            ),
                        )
                    )
        return chunks


def get_chunker(
    strategy: ChunkStrategy,
    *,
    chunk_size: int | None = None,
    overlap: int | None = None,
) -> BaseChunker:
    if strategy == "fixed":
        return FixedSizeChunker(chunk_size=chunk_size, overlap=overlap)
    if strategy == "structured":
        return StructuredChunker(max_section_chars=chunk_size, overlap=overlap)
    raise ValueError(f"Unsupported strategy: {strategy}")


def split_text_fixed(text: str, chunk_size: int, overlap: int) -> list[str]:
    normalized = text.strip()
    if not normalized:
        return []

    if overlap >= chunk_size:
        raise ValueError("chunk overlap must be smaller than chunk size")

    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(len(normalized), start + chunk_size)
        chunk_text = normalized[start:end].strip()
        if chunk_text:
            chunks.append(chunk_text)
        if end >= len(normalized):
            break
        start = max(0, end - overlap)
    return chunks


def split_document_sections(document: Document) -> list[tuple[str, str]]:
    if document.kind == "md":
        return _split_markdown_sections(document.text)
    return _split_large_plain_sections(document.text)


def _split_markdown_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_heading = "introduction"
    buffer: list[str] = []

    for line in text.splitlines():
        match = HEADING_PATTERN.match(line)
        if match:
            content = "\n".join(buffer).strip()
            if content:
                sections.append((current_heading, content))
            current_heading = match.group(2).strip()
            buffer = [line]
        else:
            buffer.append(line)

    content = "\n".join(buffer).strip()
    if content:
        sections.append((current_heading, content))
    return sections or [("full_document", text.strip())]


def _split_large_plain_sections(text: str) -> list[tuple[str, str]]:
    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= settings.max_structured_section_chars:
        return [("full_document", normalized)]
    return [
        (f"part_{index + 1}", chunk)
        for index, chunk in enumerate(
            split_text_fixed(
                normalized,
                settings.max_structured_section_chars,
                settings.fixed_chunk_overlap,
            )
        )
    ]


def _root_document_id(document: Document) -> str:
    return f"{document.title}:document"


def _section_node_id(document: Document, section_index: int) -> str:
    return f"{document.title}:section:{section_index}"


def _chunk_node_id(document: Document, section_index: int, chunk_index: int) -> str:
    return f"{document.title}:chunk:{section_index}:{chunk_index}"
