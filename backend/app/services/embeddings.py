"""Embedding services supporting ultra-light ONNX MiniLM (cloud), local SentenceTransformers, and Gemini API.

Modes via EMBEDDING_PROVIDER:
- "onnx" (default for cloud/Render): uses ChromaDB's built-in ONNXMiniLM_L6_V2 (79 MB ONNX,
  NO PyTorch/CUDA, ~220 MB total RAM, ZERO Gemini embedding quota used, ZERO HF Hub rate limits!).
- "auto": uses "onnx" when available, falling back to "local" (SentenceTransformers).
- "local": uses SentenceTransformer (sentence-transformers/all-MiniLM-L6-v2) on CPU.
- "gemini": uses Google Gemini Embedding API (optional; subject to Free Tier 100 req/min & daily cap).

All returned vectors are L2-normalized float32 arrays matching 384-dim cosine space
for ONNX/local MiniLM (so minilm_embeddings.npz loads instantly with zero API calls!).
"""

from __future__ import annotations

import logging
import re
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


class ONNXMiniLMEmbeddingService(BaseEmbeddingService):
    """Lightweight CPU ONNX all-MiniLM-L6-v2 service (NO PyTorch, NO API quota!)."""

    provider_name = "onnx"
    model_name = "sentence-transformers/all-MiniLM-L6-v2"

    def __init__(self) -> None:
        self._fn = None
        self._dimension = 384
        self._lock = threading.Lock()

    def _ensure_loaded(self) -> None:
        if self._fn is not None:
            return
        with self._lock:
            if self._fn is not None:
                return
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

            logger.info("Loading lightweight ONNX all-MiniLM-L6-v2 embedding model...")
            self._fn = ONNXMiniLM_L6_V2()
            logger.info("ONNXMiniLM_L6_V2 ready (dimension=384, zero PyTorch, zero API quota).")

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_texts(self, texts: Sequence[str], batch_size: int = 32) -> List[List[float]]:
        if not texts:
            return []
        self._ensure_loaded()
        assert self._fn is not None
        out: List[List[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            raw = self._fn(batch)
            arr = _l2_normalize(np.asarray(raw, dtype=np.float32))
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            out.extend(arr.tolist())
        return out

    def embed_query(self, query: str) -> List[float]:
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        return self.embed_texts([cleaned], batch_size=1)[0]


class GeminiEmbeddingService(BaseEmbeddingService):
    """Optional cloud embedding service using Google Gemini Embedding API."""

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
                    m = re.search(r"retry\s+in\s+(\d+(?:\.\d+)?)", str(exc), re.I)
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
                    self.model_name = candidate
                return res
            except Exception as exc:
                last_exc = exc
                msg = str(exc).lower()
                if any(k in msg for k in ("not found", "not supported", "404", "invalid argument")):
                    continue
                raise
        assert last_exc is not None
        raise last_exc

    def embed_texts(self, texts: Sequence[str], batch_size: int = 25) -> List[List[float]]:
        if not texts:
            return []
        eff_batch = max(1, min(batch_size, 25))
        all_vectors: List[List[float]] = []

        for start in range(0, len(texts), eff_batch):
            batch = list(texts[start : start + eff_batch])
            res = self._call_with_model_fallback(content=batch, task_type="retrieval_document")
            arr = np.asarray(res.get("embedding", []), dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            arr = _l2_normalize(arr)
            self._dimension = int(arr.shape[1])
            all_vectors.extend(arr.tolist())
            if start + eff_batch < len(texts):
                time.sleep(20.0)
        return all_vectors

    def embed_query(self, query: str) -> List[float]:
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValueError("Cannot embed an empty query.")
        res = self._call_with_model_fallback(content=cleaned, task_type="retrieval_query")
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
    """Return cached embedding service matching configured provider (onnx | auto | local | gemini)."""
    cfg = settings or get_settings()
    provider = cfg.embedding_provider

    # Explicit Gemini override only if user deliberately asks for it
    if provider == "gemini" and cfg.has_gemini_key and not (
        model_name and model_name.startswith("sentence-transformers/")
    ):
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

    # ONNX (default for cloud & zero-quota deploys — NO PyTorch, NO API limit!)
    if provider in {"onnx", "auto"}:
        cache_key = "onnx:all-MiniLM-L6-v2"
        with _CACHE_LOCK:
            if cache_key not in _MODEL_CACHE:
                _MODEL_CACHE[cache_key] = ONNXMiniLMEmbeddingService()
            return _MODEL_CACHE[cache_key]

    local_model = model_name or cfg.embedding_model
    cache_key = f"local:{local_model}"
    with _CACHE_LOCK:
        if cache_key not in _MODEL_CACHE:
            _MODEL_CACHE[cache_key] = EmbeddingService(model_name=local_model)
        return _MODEL_CACHE[cache_key]
