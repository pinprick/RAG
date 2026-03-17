from __future__ import annotations

from typing import Any

import requests

from .config import settings


class EmbeddingError(RuntimeError):
    """Raised when the embedding service cannot produce vectors."""


class OllamaEmbeddingClient:
    def __init__(self, base_url: str | None = None, model: str | None = None, timeout: int = 60) -> None:
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.embedding_model
        self.timeout = timeout

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        response = self._post("/api/embed", {"model": self.model, "input": texts})
        embeddings = response.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise EmbeddingError("Ollama returned an unexpected embeddings payload")
        return embeddings

    def embed_query(self, text: str) -> list[float]:
        embeddings = self.embed_texts([text])
        return embeddings[0]

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
        except requests.RequestException as exc:
            raise EmbeddingError(
                "Could not reach Ollama. Make sure the Ollama app/server is running."
            ) from exc

        if response.status_code >= 400:
            detail = _extract_error_message(response)
            raise EmbeddingError(
                f"Ollama request failed: {detail}. "
                f"Check that model '{self.model}' is installed with 'ollama pull {self.model}'."
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise EmbeddingError("Ollama returned invalid JSON") from exc
        return data


def _extract_error_message(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text.strip() or f"HTTP {response.status_code}"
    return str(payload.get("error") or payload)
