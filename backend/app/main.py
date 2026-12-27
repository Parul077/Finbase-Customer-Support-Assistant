"""FastAPI application entrypoint for the FinBase AI Customer Support Assistant."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.routes.chat import router as chat_router
from app.schemas.chat_schema import HealthResponse
from app.services.cache import QueryCache
from app.services.embeddings import get_embedding_service
from app.services.ingest import run_ingestion
from app.services.llm_service import GroundedLLMService
from app.services.memory import ConversationMemory
from app.services.retriever import HybridRetriever
from app.services.vector_store import VectorStore

logger = logging.getLogger(__name__)


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


def initialize_app_state(
    app: FastAPI,
    settings: Settings | None = None,
    background_ingest: bool = False,
) -> None:
    """Initialize shared RAG components once per process lifecycle.

    When background_ingest=True (used during FastAPI ASGI startup on cloud hosts),
    uvicorn binds its port immediately (<2s) while embedding/indexing finishes safely
    on a background daemon thread so Render never hits a port-scan timeout.
    """
    cfg = settings or get_settings()
    _configure_logging(cfg.log_level)

    embedding_service = get_embedding_service(settings=cfg)
    vector_store = VectorStore(
        persist_dir=cfg.vector_db_path,
        collection_name=cfg.collection_name,
    )
    retriever = HybridRetriever(
        vector_store=vector_store,
        embedding_service=embedding_service,
        use_hybrid=cfg.use_hybrid_search,
        vector_weight=cfg.hybrid_vector_weight,
        bm25_weight=cfg.hybrid_bm25_weight,
        min_relevance_score=cfg.min_relevance_score,
    )

    app.state.settings = cfg
    app.state.embedding_service = embedding_service
    app.state.vector_store = vector_store
    app.state.retriever = retriever
    app.state.llm_service = GroundedLLMService(settings=cfg)
    app.state.memory = ConversationMemory(max_turns=cfg.max_history_turns)
    app.state.cache = QueryCache(ttl_seconds=cfg.cache_ttl_seconds)
    app.state.ingesting = False
    app.state.metrics = {
        "total_queries": 0,
        "abstention_count": 0,
        "total_latency_ms": 0.0,
    }

    def _run_startup_ingest() -> None:
        app.state.ingesting = True
        try:
            ingest_summary = run_ingestion(
                settings=cfg,
                force_reindex=False,
                embedding_service=embedding_service,
                vector_store=vector_store,
            )
            logger.info(
                "Startup ingestion status: %s (chunks=%d, elapsed=%.2fs)",
                ingest_summary["status"],
                ingest_summary["total_chunks"],
                ingest_summary.get("elapsed_seconds", 0.0),
            )
            if cfg.use_hybrid_search:
                retriever.refresh_bm25_index()
        except Exception as exc:
            logger.exception("Startup ingestion check failed: %s", exc)
        finally:
            app.state.ingesting = False

    # Fast check: if already indexed with the matching embedding model, finish synchronously in <1s
    stored_emb = vector_store.get_collection_embedding_model()
    needs_index = vector_store.count() == 0 or stored_emb != embedding_service.model_name

    if background_ingest and needs_index:
        logger.info("Starting knowledge-base indexing in background thread so port binds immediately...")
        worker = threading.Thread(target=_run_startup_ingest, name="kb-ingest", daemon=True)
        worker.start()
    else:
        _run_startup_ingest()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    initialize_app_state(app, background_ingest=True)
    yield


def create_app() -> FastAPI:
    cfg = get_settings()
    application = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description=(
            "RAG-powered FinTech Customer Support Assistant grounded strictly in "
            "FinBase's six official financial policy PDFs (Fixed Deposits, UPI & Payments, "
            "Credit Cards, Savings Accounts, Personal Loans, and KYC & Security)."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(chat_router)

    @application.get("/", tags=["System"])
    def root() -> dict:
        return {
            "service": cfg.app_name,
            "version": cfg.app_version,
            "status": "running",
            "docs": "/docs",
            "health": "/health",
            "chat_endpoint": "POST /api/chat",
        }

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health() -> HealthResponse:
        state = application.state
        store = getattr(state, "vector_store", None)
        emb = getattr(state, "embedding_service", None)
        llm = getattr(state, "llm_service", None)
        counts = store.get_source_counts() if store else {}
        return HealthResponse(
            status="healthy" if store and store.count() > 0 else "initializing",
            app_name=cfg.app_name,
            version=cfg.app_version,
            total_chunks=store.count() if store else 0,
            documents_indexed=len(counts),
            embedding_model=emb.model_name if emb else cfg.embedding_model,
            llm_provider_configured=llm.active_provider_name if llm else "uninitialized",
            retrieval_mode="hybrid" if cfg.use_hybrid_search else "vector",
        )

    return application


app = create_app()
