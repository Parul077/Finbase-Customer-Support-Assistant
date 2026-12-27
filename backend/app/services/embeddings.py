"""Embedding services supporting lightweight Gemini API (cloud) and local SentenceTransformers.

Modes via EMBEDDING_PROVIDER:
- "auto" (default): uses Gemini Embedding API when GEMINI_API_KEY is configured
  (uses <150 MB RAM — ideal for Render Free Tier), else falls back to local MiniLM.
- "gemini": forces Google Gemini Embedding API (models/gemini-embedding-001 or text-embedding-004).
- "local": forces local SentenceTransformer (sentence-transformers/all-MiniLM-L6-v2).

All returned vectors are L2-normalized float32 arrays for consistent cosine similarity.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_MODEL_CACHE: Dict[str, "BaseEmbeddingService"] = {}
_CACHE_LOCK = threading.Lock()

_GEMINI_FALLBACK_MODELS = (
    "models/gemini-embedding-001",
    "models/text-embedding-004",
)


def _l2_normalize(vectors: np.ndarray) -> np.ndarray:
    if vectors.ndim == 1:
        norm = float(np.linalg.norm(vectors))
        return vectors / norm if norm > 0 else vectors
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return vectors / norms


class BaseEmbeddingService:
    """Common interface for embedding providers."""

    model_name: str
    provider_name: str

    @property
    def dimension(self) -> int:
        raise NotImplementedError

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        raise NotImplementedError

    def embed_query(self, query: str) -> List[float]:
        raise NotImplementedError


class GeminiEmbeddingService(BaseEmbeddingService):
    """Lightweight cloud embedding service using Google Gemini Embedding API."""

    provider_name = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str = "models/gemini-embedding-001",
        output_dimensionality: int = 768,
    ) -> None:
        if not api_key:
            raise ValueError("GEMINI_API_KEY is required for GeminiEmbeddingService.")
        self._api_key = api_key
        self.model_name = model_name if model_name.startswith("models/") else f"models/{model_name}"
        self._dimension = output_dimensionality
        self._genai = None
        self._configured = False
        self._lock = threading.Lock()

    def _ensure_configured(self) -> None:
        if self._configured:
            return
        with self._lock:
            if self._configured:
                return
            import google.generativeai as genai

            genai.configure(api_key=self._api_key)
            self._genai = genai
            self._configured = True
            logger.info(
                "GeminiEmbeddingService ready: %s (target_dim=%d)",
                self.model_name,
                self._dimension,
            )

    @property
    def dimension(self) -> int:
        return self._dimension

    def _call_embed(
        self, content: str | List[str], task_type: str, model_name: str
    ) -> dict:
        self._ensure_configured()
        assert self._genai is not None

        kwargs = {
            "model": model_name,
            "content": content,
            "task_type": task_type,
        }
        # Only pass output_dimensionality for models that support MRL truncation
        if "gemini-embedding" in model_name:
            kwargs["output_dimensionality"] = self._dimension

        max_retries = 5
        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                return self._genai.embed_content(**kwargs)
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                is_retryable = any(k in msg for k in ("429", "quota", "rate", "resource_exhausted", "unavailable", "deadline", "timeout"))
                if is_retryable and attempt < max_retries - 1:
                    import re as _re
                    m = _re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)", str(exc), _re.I)
                    wait = min(65.0, float(m.group(1)) + 2.0) if m else min(30.0, 2 ** (attempt + 2))
                    logger.warning(
                        "Gemini embed retry %d/%d after %.1fs (%s)",
                        attempt + 1,
                        max_retries,
                        wait,
                        str(exc)[:140],
                    )
                    time.sleep(wait)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def _call_with_model_fallback(
        self, content: str | List[str], task_type: str
    ) -> dict:
        candidates = [self.model_name] + [
            m for m in _GEMINI_FALLBACK_MODELS if m != self.model_name
        ]
        last_exc: Exception | None = None
        for candidate in candidates:
            try:
                res = self._call_embed(content=content, task_type=task_type, model_name=candidate)
                if candidate != self.model_name:
                    logger.info(
                        "Switched Gemini embedding model from %s to %s",
                        self.model_name,
                        candidate,
                    )
                    self.model_name = candidate
                return res
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if "not found" in msg or "not supported" in msg or "404" in msg or "invalid argument" in msg:
                    logger.warning("Model %s unavailable (%s); trying fallback...", candidate, exc)
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def embed_texts(self, texts: Sequence[str], batch_size: int = 50) -> List[List[float]]:
        if not texts:
            return []
        # Keep batch sizes <= 50 for Gemini API stability & free-tier rate limits
        eff_batch = max(1, min(batch_size, 50))
        all_vectors: List[List[float]] = []

        for start in range(0, len(texts), eff_batch):
            batch = list(texts[start : start + eff_batch])
            res = self._call_with_model_fallback(
                content=batch, task_type="retrieval_document"
            )
            emb = res.get("embedding", [])
            arr = np.asarray(emb, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            arr = _l2_normalize(arr)
            self._dimension = int(arr.shape[1])
            all_vectors.extend(arr.tolist())
            if start + eff_batch < len(texts):
                # Gentle pacing to respect Gemini free-tier RPM limits during cold ingestion
                time.sleep(0.25)

        return all_vectors

    def embed_query(self, query: str) -> List[float]:
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        res = self._call_with_model_fallback(
            content=cleaned, task_type="retrieval_query"
        )
        arr = np.asarray(res.get("embedding", []), dtype=np.float32)
        if arr.ndim > 1:
            arr = arr[0]
        arr = _l2_normalize(arr)
        self._dimension = int(arr.shape[0])
        return arr.tolist()


class EmbeddingService(BaseEmbeddingService):
    """Local CPU SentenceTransformer embedding service (offline-friendly)."""

    provider_name = "local"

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

            logger.info("Loading local embedding model: %s", self.model_name)
            try:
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
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        return self.embed_texts([cleaned], batch_size=1)[0]


def get_embedding_service(
    model_name: Optional[str] = None,
    settings: Optional[Settings] = None,
) -> BaseEmbeddingService:
    """Return cached embedding service matching configured provider (auto | gemini | local)."""
    cfg = settings or get_settings()
    provider = cfg.embedding_provider

    # Resolve "auto": prefer lightweight Gemini API when key exists; else local MiniLM
    if provider == "auto":
        use_gemini = cfg.has_gemini_key
    elif provider == "gemini":
        use_gemini = True
    elif provider == "local":
        use_gemini = False
    else:
        use_gemini = cfg.has_gemini_key

    # Explicit local model request (e.g., from ablation tests) overrides auto
    if model_name and model_name.startswith("sentence-transformers/"):
        use_gemini = False

    if use_gemini:
        chosen_model = model_name or cfg.gemini_embedding_model
        cache_key = f"gemini:{chosen_model}:{cfg.gemini_embedding_dim}"
        with _CACHE_LOCK:
            if cache_key not in _MODEL_CACHE:
                _MODEL_CACHE[cache_key] = GeminiEmbeddingService(
                    api_key=cfg.gemini_api_key,
                    model_name=chosen_model,
                    output_dimensionality=cfg.gemini_embedding_dim,
                )
            return _MODEL_CACHE[cache_key]

    local_model = model_name or cfg.embedding_model
    cache_key = f"local:{local_model}"
    with _CACHE_LOCK:
        if cache_key not in _MODEL_CACHE:
            _MODEL_CACHE[cache_key] = EmbeddingService(model_name=local_model)
        return _MODEL_CACHE[cache_key]
