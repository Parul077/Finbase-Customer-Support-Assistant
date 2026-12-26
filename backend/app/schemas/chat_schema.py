"""Pydantic schemas for FinBase Customer Support Assistant API."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class ChatRequest(BaseModel):
    """Customer question request payload."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=1500,
        description="Customer's financial support question.",
        examples=["What is the foreclosure charge if I close my personal loan within 18 months?"],
    )
    conversation_id: Optional[str] = Field(
        default=None,
        max_length=128,
        description="Optional session ID for resolving follow-up questions.",
        examples=["session_001"],
    )
    category: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional FinBase product category filter (e.g., personal_loans).",
    )
    top_k: Optional[int] = Field(
        default=None,
        ge=1,
        le=10,
        description="Optional override for number of chunks to retrieve (1-10).",
    )

    @field_validator("question")
    @classmethod
    def validate_non_blank_question(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Question cannot be empty or whitespace only.")
        return stripped

    @field_validator("category")
    @classmethod
    def normalize_category(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        stripped = value.strip().lower()
        return stripped or None


class SourceReference(BaseModel):
    """Grounded citation built strictly from retrieved chunk metadata."""

    document: str = Field(..., description="PDF filename (e.g., sample_5.pdf).")
    document_title: str = Field(..., description="Official policy title.")
    category: str = Field(..., description="Normalized product category key.")
    display_category: str = Field(..., description="Human-readable category name.")
    section: str = Field(..., description="Section heading inside the policy.")
    page: int = Field(..., ge=1, description="1-based page number inside the PDF.")
    chunk_type: str = Field(default="section", description="section | faq | table")
    policy_codes: List[str] = Field(default_factory=list, description="Policy/clause reference IDs.")
    effective_date: str = Field(default="2026-10-01", description="Document effective date.")
    relevance_score: float = Field(..., ge=0.0, le=1.0, description="Normalized hybrid relevance score.")
    vector_score: float = Field(..., ge=0.0, le=1.0, description="Dense cosine similarity score.")
    snippet: str = Field(..., description="Supporting excerpt from the retrieved chunk.")


class ChatResponse(BaseModel):
    """Structured grounded response returned by POST /api/chat."""

    answer: str
    sources: List[SourceReference] = Field(default_factory=list)
    grounded: bool
    confidence: float = Field(..., ge=0.0, le=1.0)
    conversation_id: str
    standalone_query: str
    detected_categories: List[str] = Field(default_factory=list)
    retrieval_mode: str
    llm_provider: str
    numeric_check_passed: bool = True
    cached: bool = False
    latency_ms: float


class DocumentInfo(BaseModel):
    """Metadata summary for an indexed FinBase policy PDF."""

    source: str
    category: str
    display_category: str
    title: str
    chunk_count: int
    effective_date: str


class HealthResponse(BaseModel):
    """Backend health and readiness payload."""

    status: str
    app_name: str
    version: str
    total_chunks: int
    documents_indexed: int
    embedding_model: str
    llm_provider_configured: str
    retrieval_mode: str


class ConversationMessage(BaseModel):
    role: str
    content: str
    timestamp: float


class ConversationHistoryResponse(BaseModel):
    conversation_id: str
    messages: List[ConversationMessage]


class StatsResponse(BaseModel):
    total_chunks: int
    documents_indexed: int
    source_counts: Dict[str, int]
    embedding_model: str
    retrieval_mode: str
    llm_provider_configured: str
    total_queries: int
    abstention_count: int
    avg_latency_ms: float
    cache: Dict[str, Any]
