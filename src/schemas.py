"""Pydantic request and response schemas for the Customer Support Copilot API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


class QuestionRequest(BaseModel):
    """Incoming customer support question payload."""

    question: str = Field(
        min_length=1,
        max_length=2000,
        description="Customer support question in Czech or English.",
    )

    @field_validator("question")
    @classmethod
    def validate_non_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be blank or whitespace only.")
        return cleaned


class RetrievalSource(BaseModel):
    """Metadata and similarity score for a retrieved knowledge base chunk."""

    doc_id: str
    title: str
    doc_type: str
    similarity: float


class QuestionResponse(BaseModel):
    """Structured answer payload returned by POST /ask."""

    answer: str
    context: list[str]
    sources: list[RetrievalSource]
    tools_used: list[str]
    fallback_triggered: bool
    provider: str
    latency_ms: float
    request_id: str


class ComponentHealth(BaseModel):
    """Health details for an underlying service dependency."""

    status: Literal["ok", "degraded", "error"]
    details: str


class HealthResponse(BaseModel):
    """Aggregated readiness and health payload returned by GET /health."""

    status: Literal["ok", "degraded"]
    version: str
    llm_provider: str
    llm_model: str
    components: dict[str, ComponentHealth]


class ErrorResponse(BaseModel):
    """Consistent error envelope for handled exceptions."""

    error: str
    message: str
    request_id: str
