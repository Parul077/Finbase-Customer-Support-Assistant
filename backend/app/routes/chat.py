"""FastAPI routes for chat, conversations, knowledge-base inspection, and evaluation."""

from __future__ import annotations

import json
import logging
import time
import uuid
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, HTTPException, Request, status

from app.config import DEFAULT_EFFECTIVE_DATE, DOCUMENT_CATALOG
from app.schemas.chat_schema import (
    ChatRequest,
    ChatResponse,
    ConversationHistoryResponse,
    ConversationMessage,
    DocumentInfo,
    SourceReference,
    StatsResponse,
)
from app.services.cache import QueryCache

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["FinBase Support API"])

EVAL_RESULT_PATH = (
    Path(__file__).resolve().parent.parent / "evaluation" / "results" / "latest_eval.json"
)


@router.post("/chat", response_model=ChatResponse, summary="Ask a grounded FinBase support question")
def chat_endpoint(payload: ChatRequest, request: Request) -> ChatResponse:
    """Run the full RAG pipeline: rewrite -> retrieve -> threshold -> generate -> cite."""
    start = time.perf_counter()
    state = request.app.state
    settings = state.settings
    retriever = state.retriever
    llm_service = state.llm_service
    memory = state.memory
    cache: QueryCache = state.cache

    if getattr(state, "ingesting", False) or state.vector_store.count() == 0:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Knowledge base is still initializing. Please retry in a few seconds.",
            headers={"Retry-After": "10"},
        )

    conversation_id = (payload.conversation_id or "").strip() or f"session_{uuid.uuid4().hex[:10]}"
    top_k = payload.top_k or settings.top_k

    # Retrieve session history ONLY for resolving follow-up references
    history = memory.get_history(conversation_id)

    try:
        retrieval_result = retriever.retrieve(
            query=payload.question,
            top_k=top_k,
            category_filter=payload.category,
            history=history,
            apply_threshold=True,
            deduplicate=True,
        )
    except Exception as exc:
        logger.exception("Retrieval pipeline error: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to retrieve knowledge-base documents. Please try again.",
        ) from exc

    standalone_query = retrieval_result["standalone_query"]
    chunks = retrieval_result["chunks"]
    has_context = retrieval_result["has_relevant_context"]
    detected_categories = retrieval_result["detected_categories"]
    max_vec_score = float(retrieval_result["max_vector_score"])
    retrieval_mode = retrieval_result["retrieval_mode"]

    # Check TTL cache (only for identical standalone query + filter + k)
    cache_key = cache.build_key(standalone_query, payload.category, top_k)
    cached_payload = cache.get(cache_key) if settings.enable_query_cache else None
    is_cached = cached_payload is not None

    if is_cached:
        gen_result = cached_payload
    else:
        try:
            gen_result = llm_service.generate_answer(
                question=standalone_query,
                retrieved_chunks=chunks,
                has_relevant_context=has_context,
            )
            if settings.enable_query_cache and gen_result["llm_provider"] != "safety_guard":
                cache.set(cache_key, gen_result)
        except Exception as exc:
            logger.exception("LLM generation error: %s", exc)
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail="Failed to generate an answer from the language model.",
            ) from exc

    # Update conversation memory so subsequent follow-ups stay contextual
    memory.add_exchange(conversation_id, payload.question, gen_result["answer"])

    # Compute interpretable confidence score [0, 1]
    if gen_result["grounded"] and chunks:
        top_rel = max(float(c.get("relevance_score", max_vec_score)) for c in chunks)
        confidence = round(min(1.0, max(0.0, top_rel)), 4)
    else:
        confidence = round(min(1.0, max(0.0, max_vec_score * 0.5)), 4)

    elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

    # Record lightweight observability metrics
    state.metrics["total_queries"] += 1
    state.metrics["total_latency_ms"] += elapsed_ms
    if not gen_result["grounded"]:
        state.metrics["abstention_count"] += 1

    logger.info(
        "chat | session=%s | grounded=%s | conf=%.3f | sources=%d | mode=%s | llm=%s | cached=%s | %.1fms",
        conversation_id,
        gen_result["grounded"],
        confidence,
        len(gen_result["sources"]),
        retrieval_mode,
        gen_result["llm_provider"],
        is_cached,
        elapsed_ms,
    )

    return ChatResponse(
        answer=gen_result["answer"],
        sources=[SourceReference(**s) for s in gen_result["sources"]],
        grounded=gen_result["grounded"],
        confidence=confidence,
        conversation_id=conversation_id,
        standalone_query=standalone_query,
        detected_categories=detected_categories,
        retrieval_mode=retrieval_mode,
        llm_provider=gen_result["llm_provider"],
        numeric_check_passed=gen_result["numeric_check_passed"],
        cached=is_cached,
        latency_ms=elapsed_ms,
    )


@router.get(
    "/conversations/{conversation_id}",
    response_model=ConversationHistoryResponse,
    summary="Fetch conversation message history",
)
def get_conversation(conversation_id: str, request: Request) -> ConversationHistoryResponse:
    history = request.app.state.memory.get_history(conversation_id)
    return ConversationHistoryResponse(
        conversation_id=conversation_id,
        messages=[ConversationMessage(**m) for m in history],
    )


@router.delete(
    "/conversations/{conversation_id}",
    summary="Clear a conversation session",
)
def delete_conversation(conversation_id: str, request: Request) -> Dict[str, Any]:
    existed = request.app.state.memory.clear(conversation_id)
    return {"conversation_id": conversation_id, "cleared": existed}


@router.get(
    "/documents",
    response_model=list[DocumentInfo],
    summary="List indexed FinBase knowledge-base documents",
)
def list_documents(request: Request) -> list[DocumentInfo]:
    counts = request.app.state.vector_store.get_source_counts()
    docs: list[DocumentInfo] = []
    for filename, meta in sorted(DOCUMENT_CATALOG.items()):
        docs.append(
            DocumentInfo(
                source=filename,
                category=meta["category"],
                display_category=meta["display_category"],
                title=meta["title"],
                chunk_count=counts.get(filename, 0),
                effective_date=DEFAULT_EFFECTIVE_DATE,
            )
        )
    return docs


@router.get("/stats", response_model=StatsResponse, summary="Runtime observability metrics")
def get_stats(request: Request) -> StatsResponse:
    state = request.app.state
    settings = state.settings
    counts = state.vector_store.get_source_counts()
    total_q = state.metrics["total_queries"]
    avg_latency = (
        round(state.metrics["total_latency_ms"] / total_q, 1) if total_q > 0 else 0.0
    )
    return StatsResponse(
        total_chunks=state.vector_store.count(),
        documents_indexed=len(counts),
        source_counts=counts,
        embedding_model=state.embedding_service.model_name,
        retrieval_mode="hybrid" if settings.use_hybrid_search else "vector",
        llm_provider_configured=state.llm_service.active_provider_name,
        total_queries=total_q,
        abstention_count=state.metrics["abstention_count"],
        avg_latency_ms=avg_latency,
        cache=state.cache.stats(),
    )


@router.get("/evaluation", summary="Retrieve latest measured RAG evaluation report")
def get_evaluation_report() -> Dict[str, Any]:
    if not EVAL_RESULT_PATH.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Evaluation report has not been generated yet. Run: python -m app.evaluation.evaluate",
        )
    with open(EVAL_RESULT_PATH, "r", encoding="utf-8") as fh:
        return json.load(fh)
