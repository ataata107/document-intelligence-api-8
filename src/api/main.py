from __future__ import annotations

import logging
import os
import sys

# enable src/ imports when running directly
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.models import AnalyzeRequest, AnalyzeResponse, HealthResponse
from src.core.cache import TTLCache
from src.core.config import settings
from src.core.pipeline import DocumentIntelligencePipeline, _cache

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document Intelligence API",
    description=(
        "Multi-agent pipeline that extracts entities, surfaces risk flags, "
        "and validates structured insights from unstructured documents."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline = DocumentIntelligencePipeline()


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="1.0.0",
        cache_size=_cache.size(),
        llm_mode="mock" if (settings.mock_llm or not settings.has_api_key) else "live",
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


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port, reload=True)
