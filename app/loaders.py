from __future__ import annotations

from pathlib import Path

from .config import settings
from .models import Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".py", ".swift", ".json", ".yaml", ".yml"}


def load_documents(documents_dir: Path | None = None) -> list[Document]:
    base_dir = documents_dir or settings.documents_dir
    documents: list[Document] = []

    if not base_dir.exists():
        return documents

    for path in sorted(base_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        text = _read_text_file(path)
        if not text.strip():
            continue
        documents.append(
            Document(
                source=str(path.relative_to(base_dir)),
                title=path.name,
                text=text,
                kind=path.suffix.lower().lstrip("."),
            )
        )
    return documents


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")
