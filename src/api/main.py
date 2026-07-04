from __future__ import annotations

import logging
import os
import sys
import uuid

# enable src/ imports when running directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.models import (
    AnalyzeRequest,
    AnalyzeResponse,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    SearchResponse,
    SearchResult,
)
from src.core.config import settings
from src.core.pipeline import DocumentIntelligencePipeline, _cache
from src.core.store import TFIDFDocumentStore

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document Intelligence API",
    description=(
        "Multi-agent pipeline that extracts entities, surfaces risk flags, "
        "and validates structured insights from unstructured documents. "
        "Includes a built-in TF-IDF semantic search layer for retrieval-augmented querying "
        "across your indexed document corpus."
    ),
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline = DocumentIntelligencePipeline()
_store = TFIDFDocumentStore()


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="2.0.0",
        cache_size=_cache.size(),
        llm_mode="mock" if (settings.mock_llm or not settings.has_api_key) else "live",
        indexed_documents=_store.count,
    )


@app.post("/analyze", response_model=AnalyzeResponse, tags=["pipeline"])
async def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    """
    Run the full multi-agent pipeline on the supplied document text.

    Returns extracted entities, key clauses, risk flags, a concise summary,
    action items, and a validation report — all in a single synchronous call.
    Results are cached by content hash for `CACHE_TTL_SECONDS` seconds.
    """
    try:
        result = await _pipeline.run(
            document_text=request.text,
            document_type=request.document_type.value,
        )
    except Exception as exc:
        logger.exception("Pipeline error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return AnalyzeResponse(
        pipeline_trace=result["pipeline_trace"],
        **{k: v for k, v in result.items() if k != "pipeline_trace"},
    )


@app.post("/index", response_model=IndexResponse, tags=["search"])
async def index_document(request: IndexRequest) -> IndexResponse:
    """
    Analyze a document with the full multi-agent pipeline, then persist the result
    in the in-memory TF-IDF index so it becomes retrievable via GET /search.

    If `doc_id` is not supplied, a short UUID is generated automatically.
    Re-indexing the same `doc_id` replaces the previous entry.
    """
    try:
        result = await _pipeline.run(
            document_text=request.text,
            document_type=request.document_type.value,
        )
    except Exception as exc:
        logger.exception("Pipeline error during indexing")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    doc_id = request.doc_id or str(uuid.uuid4())[:8]
    _store.add(doc_id, request.text, result)
    logger.info("Indexed document doc_id=%s (store size=%d)", doc_id, _store.count)

    return IndexResponse(
        doc_id=doc_id,
        indexed=True,
        document_type=result.get("document_type", "unknown"),
        summary=result.get("summary", []),
        store_size=_store.count,
    )


@app.get("/search", response_model=SearchResponse, tags=["search"])
async def search_documents(
    q: str = Query(..., min_length=1, description="Natural-language search query."),
    top_k: int = Query(5, ge=1, le=20, description="Maximum number of results to return."),
) -> SearchResponse:
    """
    Retrieve the most relevant indexed documents for a free-text query using
    TF-IDF cosine similarity.  Results are ranked by score descending; only
    documents with a non-zero similarity score are returned.
    """
    raw = _store.search(q, top_k=top_k)
    results = [
        SearchResult(
            doc_id=r["doc_id"],
            score=r["score"],
            document_type=r.get("document_type", "unknown"),
            preview=r.get("preview", ""),
            summary=r.get("summary", []),
            risk_flags=r.get("risk_flags", []),
            entities=r.get("entities", {}),
            complexity_score=r.get("complexity_score", 0.0),
            confidence=r.get("confidence", 0.0),
        )
        for r in raw
    ]
    return SearchResponse(query=q, total=len(results), results=results)


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port, reload=True)
