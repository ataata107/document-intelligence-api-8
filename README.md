# Document Intelligence API

A production-grade, multi-agent pipeline that transforms unstructured documents into structured intelligence: extracted entities, risk flags, action items, and a validation report — all delivered through a single REST API call. A built-in TF-IDF retrieval layer lets you build up a corpus of analyzed documents and search across them with natural-language queries.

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
                         ┌──── Retrieval layer ──────────────────────────────┐│
                         │                                                   ││
POST /index ─────────────▶   analysis result + text → TF-IDF index           ││
GET  /search?q=... ──────▶   cosine similarity rank → top-K results           ││
                         └───────────────────────────────────────────────────┘│
```

Each agent in the pipeline is independent, stateless between runs, and receives only the shared `PipelineState` object — a design that makes individual agents easy to test, swap, or parallelise.

## Key technical themes

| Concern | Approach |
|---|---|
| Reliability | Exponential-backoff retry on LLM calls (configurable `MAX_RETRIES`) |
| Performance | Content-hash TTL cache; identical requests served from memory |
| Retrieval | TF-IDF + smoothed IDF cosine similarity; zero external vector-DB dependency |
| Observability | Per-agent duration, success flag, and error list attached to every response |
| Portability | `MOCK_LLM=true` runs the full pipeline without any API key |
| Correctness | 32 automated tests covering pipeline logic, caching, store, and API contract |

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

# 5. Index documents for retrieval
curl -s -X POST http://localhost:8000/index \
  -H "Content-Type: application/json" \
  -d '{"text": "Lease agreement covering monthly rent of $1,200.", "doc_id": "lease-001"}' \
  | python -m json.tool

# 6. Search across the corpus
curl -s "http://localhost:8000/search?q=monthly+rent+payment&top_k=5" | python -m json.tool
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
Analyze a document and add it to the in-memory TF-IDF search index. Supply an optional `doc_id` for stable referencing; re-posting the same `doc_id` replaces the previous entry.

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
│   ├── main.py        # FastAPI app: /analyze, /index, /search, /health
│   └── models.py      # Pydantic request / response models
└── core/
    ├── pipeline.py    # Orchestrates agents; manages cache
    ├── state.py       # PipelineState dataclass shared across agents
    ├── cache.py       # Thread-safe TTL cache
    ├── store.py       # TF-IDF document store with cosine similarity search
    └── config.py      # Settings from environment variables
tests/
├── test_pipeline.py   # Unit + integration tests for pipeline and cache
├── test_api.py        # FastAPI endpoint contract tests
└── test_search.py     # TF-IDF store unit tests + /index and /search API tests
```
