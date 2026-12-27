"""Centralized configuration for the FinBase Customer Support Assistant backend."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Resolve paths relative to backend/ directory regardless of CWD
BACKEND_DIR = Path(__file__).resolve().parent.parent
ENV_FILE = BACKEND_DIR / ".env"

if ENV_FILE.exists():
    load_dotenv(dotenv_path=ENV_FILE)
else:
    load_dotenv()


# Canonical metadata mapping for the six FinBase knowledge-base PDFs
DOCUMENT_CATALOG: Dict[str, Dict[str, str]] = {
    "sample_1.pdf": {
        "category": "fixed_deposits_wealth",
        "display_category": "Fixed Deposits & Wealth Products",
        "title": "FinBase Fixed Deposits & Wealth Products Policy",
    },
    "sample_2.pdf": {
        "category": "payments_upi",
        "display_category": "Payments, UPI & Refund Settlement",
        "title": "FinBase Payments, UPI & Refund Settlement Policy",
    },
    "sample_3.pdf": {
        "category": "credit_cards",
        "display_category": "Credit Cards",
        "title": "FinBase Credit Cards Policy",
    },
    "sample_4.pdf": {
        "category": "savings_banking",
        "display_category": "Savings Accounts & Banking Operations",
        "title": "FinBase Savings Accounts & Banking Operations Policy",
    },
    "sample_5.pdf": {
        "category": "personal_loans",
        "display_category": "Personal Loans",
        "title": "FinBase Personal Loans Master Policy",
    },
    "sample_6.pdf": {
        "category": "kyc_security",
        "display_category": "KYC, Compliance & Security",
        "title": "FinBase KYC, Compliance & Security Policy",
    },
}

DEFAULT_EFFECTIVE_DATE = "2026-10-01"


def _resolve_backend_path(raw_path: str, fallback: Path) -> Path:
    if not raw_path:
        return fallback
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (BACKEND_DIR / p).resolve()


def _parse_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Runtime settings loaded from environment variables."""

    # App metadata
    app_name: str = "FinBase AI Customer Support Assistant"
    app_version: str = "1.0.0"

    # Paths
    data_dir: Path = Field(
        default_factory=lambda: _resolve_backend_path(
            os.getenv("DATA_DIR", "./data"), BACKEND_DIR / "data"
        )
    )
    vector_db_path: Path = Field(
        default_factory=lambda: _resolve_backend_path(
            os.getenv("VECTOR_DB_PATH", "./vector_store"), BACKEND_DIR / "vector_store"
        )
    )
    collection_name: str = Field(
        default_factory=lambda: os.getenv("COLLECTION_NAME", "finbase_knowledge_base")
    )

    # Chunking
    chunk_size: int = Field(default_factory=lambda: int(os.getenv("CHUNK_SIZE", "800")))
    chunk_overlap: int = Field(default_factory=lambda: int(os.getenv("CHUNK_OVERLAP", "120")))

    # Embeddings (auto | gemini | local)
    # "auto" uses lightweight Gemini Embedding API when GEMINI_API_KEY is configured
    # (ideal for 512 MB RAM cloud hosts like Render), otherwise falls back to local SentenceTransformers.
    embedding_provider: str = Field(
        default_factory=lambda: os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
    )
    embedding_model: str = Field(
        default_factory=lambda: os.getenv(
            "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()
    )
    gemini_embedding_model: str = Field(
        default_factory=lambda: os.getenv(
            "GEMINI_EMBEDDING_MODEL", "models/gemini-embedding-001"
        ).strip()
    )
    gemini_embedding_dim: int = Field(
        default_factory=lambda: int(os.getenv("GEMINI_EMBEDDING_DIM", "768"))
    )

    # Retrieval & safeguards
    top_k: int = Field(default_factory=lambda: int(os.getenv("TOP_K", "5")))
    use_hybrid_search: bool = Field(
        default_factory=lambda: _parse_bool(os.getenv("USE_HYBRID_SEARCH"), True)
    )
    hybrid_vector_weight: float = Field(
        default_factory=lambda: float(os.getenv("HYBRID_VECTOR_WEIGHT", "0.65"))
    )
    hybrid_bm25_weight: float = Field(
        default_factory=lambda: float(os.getenv("HYBRID_BM25_WEIGHT", "0.35"))
    )
    min_relevance_score: float = Field(
        default_factory=lambda: float(os.getenv("MIN_RELEVANCE_SCORE", "0.32"))
    )
    max_context_chunks: int = Field(
        default_factory=lambda: int(os.getenv("MAX_CONTEXT_CHUNKS", "5"))
    )

    # LLM
    llm_provider: str = Field(
        default_factory=lambda: os.getenv("LLM_PROVIDER", "auto").strip().lower()
    )
    gemini_api_key: str = Field(
        default_factory=lambda: (
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
        ).strip()
    )
    gemini_model: str = Field(
        default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()
    )
    llm_temperature: float = Field(
        default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.1"))
    )
    llm_max_output_tokens: int = Field(
        default_factory=lambda: int(os.getenv("LLM_MAX_OUTPUT_TOKENS", "700"))
    )

    # Conversation memory
    max_history_turns: int = Field(
        default_factory=lambda: int(os.getenv("MAX_HISTORY_TURNS", "6"))
    )

    # CORS
    cors_origins_raw: str = Field(
        default_factory=lambda: os.getenv(
            "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
        )
    )

    # Logging & caching
    log_level: str = Field(default_factory=lambda: os.getenv("LOG_LEVEL", "INFO"))
    enable_query_cache: bool = Field(
        default_factory=lambda: _parse_bool(os.getenv("ENABLE_QUERY_CACHE"), True)
    )
    cache_ttl_seconds: int = Field(
        default_factory=lambda: int(os.getenv("CACHE_TTL_SECONDS", "300"))
    )

    @property
    def cors_origins(self) -> List[str]:
        origins = [o.strip() for o in self.cors_origins_raw.split(",") if o.strip()]
        frontend_url = os.getenv("FRONTEND_URL", "").strip()
        if frontend_url and frontend_url not in origins:
            origins.append(frontend_url)
        return origins or ["*"]

    @property
    def has_gemini_key(self) -> bool:
        key = self.gemini_api_key
        return bool(key) and not key.startswith("your_")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
