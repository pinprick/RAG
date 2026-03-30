from __future__ import annotations

import os
from pathlib import Path

from .config import settings
from .models import Document

SUPPORTED_EXTENSIONS = {".txt", ".md", ".py", ".swift", ".json", ".yaml", ".yml"}
WORKSPACE_SCHEMA_PATTERNS = (
    "openapi*.yaml",
    "openapi*.yml",
    "openapi*.json",
    "swagger*.yaml",
    "swagger*.yml",
    "swagger*.json",
    "*schema*.json",
    "*schema*.yaml",
    "*schema*.yml",
)
IGNORED_DIRECTORY_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".deriveddata",
    "DerivedData",
    "index",
    "outputs",
}
IGNORED_WORKSPACE_PATH_FRAGMENTS = {
    "rag/documents",
    "rag/index",
}


def load_documents(
    documents_dir: Path | None = None,
    workspace_dir: Path | None = None,
) -> list[Document]:
    base_dir = documents_dir or settings.documents_dir
    workspace_root = workspace_dir or settings.workspace_dir
    documents: list[Document] = []
    seen_sources: set[str] = set()

    for path in _iter_local_document_paths(base_dir):
        _append_document(documents, seen_sources, path, relative_to=base_dir)

    for path in _iter_workspace_document_paths(workspace_root):
        _append_document(documents, seen_sources, path, relative_to=workspace_root)

    return documents


def _read_text_file(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _iter_local_document_paths(base_dir: Path) -> list[Path]:
    if not base_dir.exists():
        return []

    matched: list[Path] = []
    visited_dirs: set[Path] = set()
    stack: list[Path] = [base_dir]

    while stack:
        current_root = stack.pop()
        try:
            resolved_root = current_root.resolve()
        except OSError:
            continue

        if resolved_root in visited_dirs:
            continue
        visited_dirs.add(resolved_root)

        try:
            entries = sorted(current_root.iterdir(), key=lambda entry: entry.name)
        except OSError:
            continue

        for entry in entries:
            if entry.name in IGNORED_DIRECTORY_NAMES:
                continue
            if entry.is_dir():
                stack.append(entry)
                continue
            if entry.is_file() and entry.suffix.lower() in SUPPORTED_EXTENSIONS:
                matched.append(entry)

    return matched


def _iter_workspace_document_paths(workspace_root: Path) -> list[Path]:
    if not workspace_root.exists():
        return []

    matched: set[Path] = set()
    for path in workspace_root.rglob("*"):
        if not path.is_file():
            continue
        if _is_workspace_document_path(path, workspace_root):
            matched.add(path)

    return sorted(matched)


def _is_workspace_document_path(path: Path, workspace_root: Path) -> bool:
    try:
        relative_path = path.relative_to(workspace_root)
    except ValueError:
        return False

    relative_text = relative_path.as_posix()
    parts = set(relative_path.parts)
    if parts & IGNORED_DIRECTORY_NAMES:
        return False
    if any(fragment in relative_text for fragment in IGNORED_WORKSPACE_PATH_FRAGMENTS):
        return False

    suffix = path.suffix.lower()
    name = path.name.lower()
    if suffix == ".md":
        return True
    if name.startswith("readme"):
        return suffix in SUPPORTED_EXTENSIONS
    if "/docs/" in f"/{relative_text}/":
        return suffix in SUPPORTED_EXTENSIONS

    return any(path.match(pattern) for pattern in WORKSPACE_SCHEMA_PATTERNS)


def _append_document(
    documents: list[Document],
    seen_sources: set[str],
    path: Path,
    relative_to: Path,
) -> None:
    text = _read_text_file(path)
    if not text.strip():
        return

    source = str(path.relative_to(relative_to))
    if source in seen_sources:
        return
    seen_sources.add(source)

    documents.append(
        Document(
            source=source,
            title=path.name,
            text=text,
            kind=path.suffix.lower().lstrip("."),
        )
    )
