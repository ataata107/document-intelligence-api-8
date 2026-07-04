from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class DocumentType(str, Enum):
    contract = "contract"
    invoice = "invoice"
    report = "report"
    general = "general"
    unknown = "unknown"


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Document text to analyze.")
    document_type: DocumentType = Field(DocumentType.unknown, description="Optional type hint.")

    @field_validator("text")
    @classmethod
    def text_not_whitespace(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class RiskFlag(BaseModel):
    clause_id: str
    severity: str
    reason: str


class KeyClause(BaseModel):
    id: str
    text: str
    type: str


class ValidationResult(BaseModel):
    is_consistent: bool
    completeness_score: float
    overall_quality: str
    missing_fields: list[str]
    validated_entities: dict[str, list[str]]


class PipelineTrace(BaseModel):
    agent_steps: list[dict[str, Any]]
    errors: list[str]
    warnings: list[str]


class AnalyzeResponse(BaseModel):
    document_type: str
    entities: dict[str, list[str]]
    key_clauses: list[dict[str, Any]]
    metadata: dict[str, Any]
    risk_flags: list[dict[str, Any]]
    summary: list[str]
    sentiment: str
    complexity_score: float
    action_items: list[str]
    confidence: float
    validation: dict[str, Any]
    pipeline_trace: PipelineTrace


class HealthResponse(BaseModel):
    status: str
    version: str
    cache_size: int
    llm_mode: str
