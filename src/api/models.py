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
    indexed_documents: int


class IndexRequest(BaseModel):
    text: str = Field(..., min_length=10, description="Document text to analyze and index.")
    document_type: DocumentType = Field(DocumentType.unknown, description="Optional type hint.")
    doc_id: str | None = Field(None, description="Optional stable identifier; auto-generated if omitted.")

    @field_validator("text")
    @classmethod
    def text_not_whitespace(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class IndexResponse(BaseModel):
    doc_id: str
    indexed: bool
    document_type: str
    summary: list[str]
    store_size: int


class SearchResult(BaseModel):
    doc_id: str
    score: float
    document_type: str
    preview: str
    summary: list[str]
    risk_flags: list[dict[str, Any]]
    entities: dict[str, list[str]]
    complexity_score: float
    confidence: float


class SearchResponse(BaseModel):
    query: str
    total: int
    results: list[SearchResult]


class GraphNeighbour(BaseModel):
    entity: str
    type: str
    weight: int
    shared_doc_ids: list[str]


class GraphEntityResponse(BaseModel):
    entity: str
    type: str
    document_count: int
    doc_ids: list[str]
    related_entities: list[GraphNeighbour]


class GraphRelatedResponse(BaseModel):
    entity: str
    related: list[GraphNeighbour]


class GraphSharedResponse(BaseModel):
    entity_a: str
    entity_b: str
    shared_doc_ids: list[str]


class GraphEntitySummary(BaseModel):
    entity: str
    type: str
    document_count: int


class GraphStatsResponse(BaseModel):
    entity_count: int
    edge_count: int
    document_count: int
    top_entities: list[GraphEntitySummary]


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, description="Natural-language question to answer.")
    top_k: int = Field(5, ge=1, le=20, description="Maximum source documents to retrieve.")

    @field_validator("question")
    @classmethod
    def question_not_whitespace(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("question must not be blank")
        return v


class AskSource(BaseModel):
    doc_id: str
    score: float
    preview: str
    via_graph: bool = False


class AskResponse(BaseModel):
    question: str
    answer: str
    sources: list[AskSource]
    entity_context: list[str]
    retrieval_strategy: str
