from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class Settings:
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[1])
    documents_dir: Path = field(init=False)
    index_dir: Path = field(init=False)
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "nomic-embed-text"
    fixed_chunk_size: int = 800
    fixed_chunk_overlap: int = 120
    search_default_top_k: int = 5
    max_structured_section_chars: int = 1600

    def __post_init__(self) -> None:
        self.documents_dir = self.base_dir / "documents"
        self.index_dir = self.base_dir / "index"

    def index_file(self, strategy: str) -> Path:
        return self.index_dir / f"{strategy}.faiss"

    def metadata_file(self, strategy: str) -> Path:
        return self.index_dir / f"{strategy}_metadata.json"


settings = Settings()
