from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]
DOCUMENTS_DIR = BASE_DIR / "documents"


SAMPLE_FILES = {
    "rag_intro.md": """# Retrieval-Augmented Generation

RAG combines retrieval with generation. A user asks a question, the system finds relevant context, and a language model answers with that context.

## Why indexing matters

Chunking, embeddings, and a searchable vector index are the practical core of a simple RAG pipeline.

## Evaluation ideas

You can compare chunking strategies by measuring chunk count, average chunk size, and retrieval quality on a few manual queries.
""",
    "ollama_notes.txt": """Ollama runs models locally and exposes a simple HTTP API.
For embeddings, a project can call the /api/embed endpoint and send a model name plus input text.
If Ollama is not running or the embedding model is missing, the application should return a clear error message.
""",
    "vector_search.md": """# Vector Search

Vector search maps text into dense vectors and compares them in embedding space.

## Cosine similarity

One common baseline is L2 normalization followed by inner product search.

## Metadata

Good metadata makes search results easier to inspect because you can show the file, section, and chunk identifier.
""",
    "chunking_guide.py": '''"""
Small pseudo-module that describes chunking choices.
"""

FIXED_CHUNKING = {
    "chunk_size": 800,
    "overlap": 120,
}


def describe_structured_chunking():
    return "Structured chunking follows document sections such as markdown headings."
''',
    "mcp_config.yaml": """project: local-rag-baseline
topics:
  - mcp
  - rag
  - embeddings
notes:
  - Keep the implementation small and readable.
  - Prefer explicit metadata over anonymous dictionaries.
""",
}


def main() -> None:
    DOCUMENTS_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in SAMPLE_FILES.items():
        (DOCUMENTS_DIR / filename).write_text(content.strip() + "\n", encoding="utf-8")
    print(f"Created {len(SAMPLE_FILES)} sample files in {DOCUMENTS_DIR}")


if __name__ == "__main__":
    main()
