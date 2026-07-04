from __future__ import annotations

import logging
import os
import re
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
    AskRequest,
    AskResponse,
    AskSource,
    GraphEntityResponse,
    GraphEntitySummary,
    GraphNeighbour,
    GraphRelatedResponse,
    GraphSharedResponse,
    GraphStatsResponse,
    HealthResponse,
    IndexRequest,
    IndexResponse,
    SearchResponse,
    SearchResult,
)
from src.core.config import settings
from src.core.graph import EntityKnowledgeGraph
from src.core.pipeline import DocumentIntelligencePipeline, _cache
from src.core.store import TFIDFDocumentStore
from src.core.synthesizer import AnswerSynthesizer

logging.basicConfig(level=getattr(logging, settings.log_level.upper(), logging.INFO))
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Document Intelligence API",
    description=(
        "Multi-agent pipeline for document intelligence: entity extraction, risk flagging, "
        "and validation. Includes TF-IDF retrieval, an entity knowledge graph, and a hybrid "
        "RAG synthesizer (POST /ask) that merges both retrieval modes and produces grounded, "
        "cited answers to free-text questions."
    ),
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline = DocumentIntelligencePipeline()
_store = TFIDFDocumentStore()
_graph = EntityKnowledgeGraph()
_synthesizer = AnswerSynthesizer()


@app.get("/health", response_model=HealthResponse, tags=["ops"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        version="4.0.0",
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
    entities_added = _graph.add_document(doc_id, result.get("entities", {}))
    logger.info(
        "Indexed doc_id=%s (store=%d, graph nodes=%d, entities_added=%d)",
        doc_id, _store.count, _graph.stats["entity_count"], entities_added,
    )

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


@app.get("/graph/stats", response_model=GraphStatsResponse, tags=["graph"])
async def graph_stats() -> GraphStatsResponse:
    """
    Return high-level statistics for the entity knowledge graph: total nodes,
    edges, documents, and the top-10 most-referenced entities.
    """
    stats = _graph.stats
    top = _graph.list_entities(limit=10)
    return GraphStatsResponse(
        entity_count=stats["entity_count"],
        edge_count=stats["edge_count"],
        document_count=stats["document_count"],
        top_entities=[GraphEntitySummary(**e) for e in top],
    )


@app.get("/graph/entity/{entity_name}", response_model=GraphEntityResponse, tags=["graph"])
async def get_entity(entity_name: str) -> GraphEntityResponse:
    """
    Look up a specific entity node.  Returns the entity's canonical form, type,
    which documents it appears in, and its top-10 co-occurring neighbour entities.
    """
    node = _graph.get_entity(entity_name)
    if node is None:
        raise HTTPException(status_code=404, detail=f"Entity '{entity_name}' not found in graph.")
    return GraphEntityResponse(
        entity=node["entity"],
        type=node["type"],
        document_count=node["document_count"],
        doc_ids=node["doc_ids"],
        related_entities=[GraphNeighbour(**n) for n in node["related_entities"]],
    )


@app.get("/graph/related", response_model=GraphRelatedResponse, tags=["graph"])
async def get_related_entities(
    entity: str = Query(..., min_length=1, description="Entity name to find neighbours for."),
    top_k: int = Query(10, ge=1, le=50, description="Number of related entities to return."),
) -> GraphRelatedResponse:
    """
    Return the top-K entities most frequently co-occurring with `entity` across
    indexed documents, ranked by co-occurrence weight descending.
    """
    related = _graph.get_related(entity, top_k=top_k)
    if not related and _graph.get_entity(entity) is None:
        raise HTTPException(status_code=404, detail=f"Entity '{entity}' not found in graph.")
    return GraphRelatedResponse(
        entity=entity,
        related=[GraphNeighbour(**n) for n in related],
    )


@app.get("/graph/shared", response_model=GraphSharedResponse, tags=["graph"])
async def get_shared_documents(
    entity_a: str = Query(..., min_length=1, description="First entity."),
    entity_b: str = Query(..., min_length=1, description="Second entity."),
) -> GraphSharedResponse:
    """
    Return the list of document IDs that contain both `entity_a` and `entity_b`,
    enabling cross-document relationship discovery between any pair of entities.
    """
    shared = _graph.find_shared_documents(entity_a, entity_b)
    return GraphSharedResponse(entity_a=entity_a, entity_b=entity_b, shared_doc_ids=shared)


@app.post("/ask", response_model=AskResponse, tags=["rag"])
async def ask(request: AskRequest) -> AskResponse:
    """
    Answer a natural-language question over the indexed document corpus using
    hybrid retrieval: TF-IDF cosine similarity search is combined with entity-graph
    expansion (any entity name found in the query is looked up in the knowledge
    graph, and the documents it appears in are added to the candidate set).

    The merged candidate set is then passed to an answer synthesizer which
    produces a grounded, cited answer referencing source document IDs.
    """
    q = request.question

    if _store.count == 0:
        return AskResponse(
            question=q,
            answer="The document index is empty. Index some documents via POST /index first.",
            sources=[],
            entity_context=[],
            retrieval_strategy="empty_index",
        )

    # Step 1: TF-IDF retrieval
    tfidf_hits = _store.search(q, top_k=request.top_k)
    tfidf_ids = {r["doc_id"] for r in tfidf_hits}

    # Step 2: graph expansion — any token in the question that maps to a known entity
    tokens = re.findall(r"[a-z]{2,}", q.lower())
    entity_context: list[str] = []
    graph_doc_ids: set[str] = set()
    for token in tokens:
        node = _graph.get_entity(token)
        if node:
            entity_context.append(node["entity"])
            graph_doc_ids.update(node["doc_ids"])

    extra_ids = graph_doc_ids - tfidf_ids

    # Step 3: merge retrieved records
    context_docs: list[dict] = list(tfidf_hits)
    for doc_id in extra_ids:
        rec = _store.get_doc(doc_id)
        if rec:
            rec["score"] = 0.0
            context_docs.append(rec)

    retrieval_strategy = (
        "graph_expanded" if extra_ids
        else "tfidf_only" if context_docs
        else "empty_index"
    )

    # Step 4: synthesize grounded answer
    try:
        answer = await _synthesizer.synthesize(q, context_docs)
    except Exception as exc:
        logger.exception("Synthesizer error")
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    sources = [
        AskSource(
            doc_id=r["doc_id"],
            score=round(r.get("score", 0.0), 4),
            preview=r.get("preview", "")[:200],
            via_graph=r["doc_id"] in extra_ids,
        )
        for r in context_docs
    ]

    return AskResponse(
        question=q,
        answer=answer,
        sources=sources,
        entity_context=entity_context,
        retrieval_strategy=retrieval_strategy,
    )


@app.exception_handler(Exception)
async def generic_error_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Unhandled error: %s", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host=settings.api_host, port=settings.api_port, reload=True)
