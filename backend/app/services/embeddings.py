"""Cached SentenceTransformer embedding service with normalized cosine vectors."""

from __future__ import annotations

import logging
import threading
from typing import Dict, List, Sequence

import numpy as np

logger = logging.getLogger(__name__)

_MODEL_CACHE: Dict[str, "EmbeddingService"] = {}
_CACHE_LOCK = threading.Lock()


class EmbeddingService:
    """Thread-safe wrapper around a SentenceTransformer embedding model."""

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model = None
        self._dimension: int | None = None
        self._load_lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._load_lock:
            if self._model is not None:
                return
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model: %s", self.model_name)
            try:
                # Prefer local cache first so startup is fast and works offline
                self._model = SentenceTransformer(self.model_name, local_files_only=True)
                logger.info("Loaded embedding model from local cache: %s", self.model_name)
            except Exception:
                logger.info("Model not in local cache; downloading: %s", self.model_name)
                self._model = SentenceTransformer(self.model_name)

            dim_fn = getattr(self._model, "get_embedding_dimension", None) or self._model.get_sentence_embedding_dimension
            self._dimension = int(dim_fn())
            logger.info(
                "Embedding model ready: %s (dimension=%d)",
                self.model_name,
                self._dimension,
            )

    @property
    def dimension(self) -> int:
        self._ensure_loaded()
        assert self._dimension is not None
        return self._dimension

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        """Encode multiple texts into L2-normalized embedding vectors."""
        if not texts:
            return []
        self._ensure_loaded()
        vectors = self._model.encode(
            list(texts),
            batch_size=batch_size,
            show_progress_bar=False,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32).tolist()

    def embed_query(self, query: str) -> List[float]:
        """Encode a single customer query into an L2-normalized embedding vector."""
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        return self.embed_texts([cleaned], batch_size=1)[0]


def get_embedding_service(
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> EmbeddingService:
    """Return a shared cached EmbeddingService instance per model name."""
    with _CACHE_LOCK:
        if model_name not in _MODEL_CACHE:
            _MODEL_CACHE[model_name] = EmbeddingService(model_name=model_name)
        return _MODEL_CACHE[model_name]
