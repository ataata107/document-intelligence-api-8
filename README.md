# Document Intelligence API

A production-grade, multi-agent pipeline that transforms unstructured documents into structured intelligence: extracted entities, risk flags, action items, and a validation report — all delivered through a single REST API call.

Two retrieval layers sit behind the pipeline: a **TF-IDF vector search index** for semantic document retrieval and an **entity knowledge graph** for cross-document relationship discovery. A third layer — the **hybrid RAG synthesizer** — closes the loop: it merges TF-IDF hits with graph-expanded candidate documents and synthesizes a grounded, cited natural-language answer to any free-text question.

## What it does

```
                         ┌──── Analysis pipeline ────────────────────────────┐
                         │                                                   │
Document text            │  ┌──────────┐  ┌───────────┐  ┌────────┐  ┌─────┐│
───────────────POST /analyze▶│ Planner  │─▶│ Extractor │─▶│Analyzer│─▶│Valid││
                         │  └──────────┘  └───────────┘  └────────┘  └──┬──┘│
                         └─────────────────────────────────────────────┘ │   │
                                                                          │   │
                Structured JSON ◀─────────────────────────────────────────┘   │
                                                                              │
         ┌──── Retrieval layer 1: TF-IDF ───────────────────────────────────┐ │
         │  POST /index ──▶  analyze + store in TF-IDF index               │ │
         │  GET  /search  ──▶  cosine similarity rank → top-K results       │ │
         └──────────────────────────────────────────────────────────────────┘ │
                                                                              │
         ┌──── Retrieval layer 2: entity knowledge graph ───────────────────┐ │
         │  POST /index ──▶  extract entities → populate graph nodes+edges  │ │
         │  GET  /graph/stats          ──▶  node/edge/doc counts + top entities │
         │  GET  /graph/entity/{name}  ──▶  node metadata + top neighbours  │ │
         │  GET  /graph/related        ──▶  highest-weight co-entities      │ │
         │  GET  /graph/shared         ──▶  docs containing two entities    │ │
         └──────────────────────────────────────────────────────────────────┘ │
                                                                              │
         ┌──── RAG answer synthesis ────────────────────────────────────────┐ │
         │  POST /ask  ──▶  TF-IDF search                                   │ │
         │               + graph expansion (entity tokens in query)         │ │
         │               + AnswerSynthesizer → grounded cited answer        │ │
         └──────────────────────────────────────────────────────────────────┘ │
```

Each agent in the pipeline is independent, stateless between runs, and receives only the shared `PipelineState` object — a design that makes individual agents easy to test, swap, or parallelise.

## Key technical themes

| Concern | Approach |
|---|---|
| Reliability | Exponential-backoff retry on LLM calls (configurable `MAX_RETRIES`) |
| Performance | Content-hash TTL cache; identical requests served from memory |
| Retrieval (vector) | TF-IDF + smoothed IDF cosine similarity; zero external vector-DB dependency |
| Retrieval (graph) | Co-occurrence knowledge graph; cross-document entity relationship discovery |
| Hybrid RAG | Both retrieval modes served by a single `/index` call |
| Answer synthesis | `POST /ask` merges TF-IDF + graph-expanded docs, synthesizes grounded cited answer |
| Observability | Per-agent duration, success flag, and error list attached to every response |
| Portability | `MOCK_LLM=true` runs the full pipeline without any API key |
| Correctness | 66 automated tests covering pipeline, cache, TF-IDF store, graph, synthesizer, and API contract |

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Optional: add your Anthropic key for live LLM responses
cp .env.example .env
# edit .env → ANTHROPIC_API_KEY=sk-ant-...

# 3. Run in mock mode (no API key needed)
MOCK_LLM=true python -m uvicorn src.api.main:app --reload

# 4. Analyze a one-off document
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"text": "Service Agreement between Acme Corp and Globex LLC. Payment $5,000/month within 30 days.", "document_type": "contract"}' \
  | python -m json.tool

# 5. Index documents for retrieval (populates both TF-IDF index AND entity graph)
curl -s -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"text": "Lease agreement between Acme Corp and Globex LLC covering monthly rent of $1,200.", "doc_id": "lease-001"}' \
  | python -m json.tool

# 6. Search across the corpus (TF-IDF vector retrieval)
curl -s "http://localhost:8000/search?q=monthly+rent+payment&top_k=5" | python -m json.tool

# 7. Explore the entity knowledge graph
curl -s "http://localhost:8000/graph/stats" | python -m json.tool
curl -s "http://localhost:8000/graph/entity/Acme%20Corp" | python -m json.tool
curl -s "http://localhost:8000/graph/related?entity=Acme+Corp&top_k=5" | python -m json.tool
curl -s "http://localhost:8000/graph/shared?entity_a=Acme+Corp&entity_b=Globex+LLC" | python -m json.tool

# 8. Ask a free-text question — hybrid retrieval + grounded answer synthesis
curl -s -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the payment terms and involved parties?", "top_k": 5}' \
  | python -m json.tool
```

## Run tests

```bash
MOCK_LLM=true python -m pytest tests/ -v
```

## API reference

### `POST /analyze`
Run the full multi-agent pipeline and return a one-shot structured result (not persisted to the search index).

**Request**
```json
{
  "text": "<document text>",
  "document_type": "contract | invoice | report | general | unknown"
}
```

**Response**
```json
{
  "document_type": "contract",
  "entities": {
    "dates": ["2025-01-15", "2025-12-31"],
    "amounts": ["$50,000", "$5,000/month"],
    "parties": ["Acme Corp", "Globex LLC"]
  },
  "key_clauses": [
    {"id": "CL-001", "text": "Payment shall be due within 30 days of invoice.", "type": "payment_terms"}
  ],
  "metadata": {"word_count": 1247, "language": "en", "has_tables": false, "has_signatures": true},
  "risk_flags": [
    {"clause_id": "CL-002", "severity": "medium", "reason": "Short termination notice may create operational risk."}
  ],
  "summary": ["12-month agreement between Acme Corp and Globex LLC.", "Monthly retainer of $5,000."],
  "sentiment": "neutral",
  "complexity_score": 0.42,
  "action_items": ["Legal review of termination clause.", "Finance to set up recurring ACH payment."],
  "confidence": 0.87,
  "validation": {
    "is_consistent": true,
    "completeness_score": 0.91,
    "overall_quality": "high",
    "missing_fields": ["governing_law"],
    "validated_entities": {"amounts": ["50000.00 USD", "5000.00 USD/month"]}
  },
  "pipeline_trace": {
    "agent_steps": [
      {"agent": "planner",   "duration_ms": 11.2, "success": true},
      {"agent": "extractor", "duration_ms": 14.8, "success": true},
      {"agent": "analyzer",  "duration_ms": 12.1, "success": true},
      {"agent": "validator", "duration_ms": 10.9, "success": true}
    ],
    "errors": [],
    "warnings": []
  }
}
```

### `POST /index`
Analyze a document and add it to **both** the TF-IDF search index and the entity knowledge graph. Supply an optional `doc_id` for stable referencing; re-posting the same `doc_id` replaces the previous entry in both stores.

**Request**
```json
{"text": "...", "document_type": "contract", "doc_id": "contract-42"}
```

**Response**
```json
{"doc_id": "contract-42", "indexed": true, "document_type": "contract", "summary": ["..."], "store_size": 7}
```

### `GET /search?q=<query>&top_k=<n>`
Return the top-K most semantically similar indexed documents for a free-text query. Results are ranked by TF-IDF cosine similarity and include the full analysis snapshot.

**Response**
```json
{
  "query": "monthly rent payment",
  "total": 2,
  "results": [
    {
      "doc_id": "lease-001",
      "score": 0.8712,
      "document_type": "contract",
      "preview": "Lease agreement covering monthly rent of $1,200...",
      "summary": ["12-month residential lease.", "Rent due on the 1st."],
      "risk_flags": [],
      "entities": {"amounts": ["$1,200"], "parties": ["Tenant", "Landlord"]},
      "complexity_score": 0.31,
      "confidence": 0.89
    }
  ]
}
```

### `GET /graph/stats`
High-level statistics for the entity knowledge graph: node count, edge count, document count, and the top-10 most-referenced entities.

**Response**
```json
{
  "entity_count": 47,
  "edge_count": 183,
  "document_count": 12,
  "top_entities": [
    {"entity": "Acme Corp", "type": "parties", "document_count": 7},
    {"entity": "Globex LLC", "type": "parties", "document_count": 5}
  ]
}
```

### `GET /graph/entity/{entity_name}`
Retrieve a single entity node: its canonical form, type, which documents it appears in, and its top-10 highest-weight co-occurring neighbour entities.

**Response**
```json
{
  "entity": "Acme Corp",
  "type": "parties",
  "document_count": 3,
  "doc_ids": ["contract-1", "contract-2", "lease-001"],
  "related_entities": [
    {"entity": "Globex LLC", "type": "parties", "weight": 2, "shared_doc_ids": ["contract-1", "contract-2"]}
  ]
}
```

### `GET /graph/related?entity=<name>&top_k=<n>`
Return the top-K entities most frequently co-occurring with `entity` across all indexed documents, ranked by co-occurrence weight.

### `GET /graph/shared?entity_a=<name>&entity_b=<name>`
Return the list of document IDs that contain *both* `entity_a` and `entity_b` — enables cross-document relationship discovery between any pair of entities.

**Response**
```json
{
  "entity_a": "Acme Corp",
  "entity_b": "Globex LLC",
  "shared_doc_ids": ["contract-1", "contract-2"]
}
```

### `POST /ask`
Answer a free-text question over the indexed corpus using **hybrid retrieval + answer synthesis**:

1. **TF-IDF retrieval** — cosine similarity search returns the top-K most relevant documents.
2. **Graph expansion** — any token in the question that matches a known entity is looked up in the knowledge graph; the documents it appears in are added to the candidate set (tagged `via_graph: true`).
3. **Answer synthesis** — the merged candidate set is passed to `AnswerSynthesizer`, which assembles a context block and calls the LLM (or returns a deterministic mock) to produce a grounded, cited answer.

**Request**
```json
{"question": "What are the payment terms and involved parties?", "top_k": 5}
```

**Response**
```json
{
  "question": "What are the payment terms and involved parties?",
  "answer": "Based on 2 retrieved source(s): [lease-001] Lease covering monthly rent of $1,200 due on the 1st. | [contract-42] Payment $5,000/month within 30 days.",
  "sources": [
    {"doc_id": "lease-001", "score": 0.8712, "preview": "Lease agreement between...", "via_graph": false},
    {"doc_id": "contract-42", "score": 0.0, "preview": "Service Agreement between Acme...", "via_graph": true}
  ],
  "entity_context": ["Acme Corp"],
  "retrieval_strategy": "graph_expanded"
}
```

`retrieval_strategy` is one of `"tfidf_only"`, `"graph_expanded"`, or `"empty_index"`.

### `GET /health`
Returns service status, cache size, indexed document count, and whether the pipeline is in live or mock LLM mode.

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | _(none)_ | Anthropic API key. Omit to run in mock mode. |
| `MODEL` | `claude-haiku-4-5-20251001` | Claude model to use. |
| `MOCK_LLM` | `false` | Force deterministic mock responses. |
| `CACHE_TTL_SECONDS` | `300` | How long identical requests are served from cache. |
| `MAX_RETRIES` | `3` | LLM call retry attempts before raising. |
| `RETRY_DELAY_SECONDS` | `1.0` | Base delay for exponential backoff. |
| `API_HOST` | `0.0.0.0` | Bind address for uvicorn. |
| `API_PORT` | `8000` | Port for uvicorn. |

## Project structure

```
src/
├── agents/
│   ├── base.py        # Abstract base: retry logic, LLM call, mock fallback
│   ├── planner.py     # Infers document type; produces extraction plan
│   ├── extractor.py   # Pulls entities, clauses, and document metadata
│   ├── analyzer.py    # Risk flags, summary bullets, complexity scoring
│   └── validator.py   # Consistency check, completeness scoring
├── api/
│   ├── main.py        # FastAPI app: /analyze, /index, /search, /graph/*, /health
│   └── models.py      # Pydantic request / response models
└── core/
    ├── pipeline.py    # Orchestrates agents; manages cache
    ├── state.py       # PipelineState dataclass shared across agents
    ├── cache.py       # Thread-safe TTL cache
    ├── store.py       # TF-IDF document store with cosine similarity search
    ├── graph.py       # Entity knowledge graph: co-occurrence nodes + weighted edges
    ├── synthesizer.py # AnswerSynthesizer: context assembly + LLM/mock answer generation
    └── config.py      # Settings from environment variables
tests/
├── test_pipeline.py   # Unit + integration tests for pipeline and cache
├── test_api.py        # FastAPI endpoint contract tests
├── test_search.py     # TF-IDF store unit tests + /index and /search API tests
├── test_graph.py      # Entity graph unit tests + /graph/* API tests
└── test_ask.py        # AnswerSynthesizer unit tests + POST /ask API tests
```
