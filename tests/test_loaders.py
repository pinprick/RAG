from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.loaders import load_documents


class LoadDocumentsTests(unittest.TestCase):
    def test_load_documents_includes_workspace_docs_and_skips_runtime_data(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            documents_dir = workspace / "rag" / "documents"
            documents_dir.mkdir(parents=True)
            (documents_dir / "seed.txt").write_text("seed document", encoding="utf-8")

            (workspace / "README.md").write_text("# Root README", encoding="utf-8")
            (workspace / "docs").mkdir()
            (workspace / "docs" / "project-architecture.md").write_text(
                "# Architecture\nThe iOS app talks to RAG and MCP.",
                encoding="utf-8",
            )
            (workspace / "APIClient").mkdir()
            (workspace / "APIClient" / "README_RAG.md").write_text(
                "# RAG integration",
                encoding="utf-8",
            )
            (workspace / "openapi.json").write_text('{"openapi":"3.1.0"}', encoding="utf-8")

            ignored_dir = workspace / "rag" / "documents"
            (ignored_dir / "ignored.md").write_text("# Ignore me", encoding="utf-8")

            documents = load_documents(documents_dir=documents_dir, workspace_dir=workspace)
            sources = {document.source for document in documents}

            self.assertIn("seed.txt", sources)
            self.assertIn("README.md", sources)
            self.assertIn("docs/project-architecture.md", sources)
            self.assertIn("APIClient/README_RAG.md", sources)
            self.assertIn("openapi.json", sources)
            self.assertNotIn("rag/documents/ignored.md", sources)


if __name__ == "__main__":
    unittest.main()
