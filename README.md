# Document Intelligence API

A production-grade, multi-agent pipeline that transforms unstructured documents into structured intelligence: extracted entities, risk flags, action items, and a validation report — all delivered through a single REST API call.

## What it does

```
Document text
    │
    ▼
┌─────────────┐     ┌───────────────┐     ┌──────────────┐     ┌─────────────┐
│   Planner   │────▶│   Extractor   │────▶│   Analyzer   │────▶│  Validator  │
│             │     │               │     │              │     │             │
│ Infers type │     │ Pulls entities│     │ Risk flags   │     │ Cross-checks│
│ Builds plan │     │ clauses, meta │     │ Summaries    │     │ Consistency │
└─────────────┘     └───────────────┘     └──────────────┘     └─────────────┘
                                                                      │
                                                                      ▼
                                                             Structured JSON output
```

Each agent in the pipeline is independent, stateless between runs, and receives only the shared `PipelineState` object — a design that makes individual agents easy to test, swap, or parallelise.

## Key technical themes

| Concern | Approach |
|---|---|
| Reliability | Exponential-backoff retry on LLM calls (configurable `MAX_RETRIES`) |
| Performance | Content-hash TTL cache; identical requests served from memory |
| Observability | Per-agent duration, success flag, and error list attached to every response |
| Portability | `MOCK_LLM=true` runs the full pipeline without any API key |
| Correctness | 15 automated tests covering pipeline logic, caching, and API contract |

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Optional: add your Anthropic key for live LLM responses
cp .env.example .env
# edit .env → ANTHROPIC_API_KEY=sk-ant-...

# 3. Run in mock mode (no API key needed)
MOCK_LLM=true python -m uvicorn src.api.main:app --reload

# 4. Send a document
curl -s -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "text": "This Service Agreement is between Acme Corp and Globex LLC dated Jan 15 2025. Payment of $5,000/month is due within 30 days of invoice. Either party may terminate with 60 days written notice.",
    "document_type": "contract"
  }' | python -m json.tool
```

## Run tests

```bash
MOCK_LLM=true python -m pytest tests/ -v
```

## API reference

### `POST /analyze`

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

### `GET /health`
Returns service status, cache size, and whether the pipeline is in live or mock LLM mode.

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
│   ├── main.py        # FastAPI app, CORS, error handling
│   └── models.py      # Pydantic request / response models
└── core/
    ├── pipeline.py    # Orchestrates agents; manages cache
    ├── state.py       # PipelineState dataclass shared across agents
    ├── cache.py       # Thread-safe TTL cache
    └── config.py      # Settings from environment variables
tests/
├── test_pipeline.py   # Unit + integration tests for pipeline and cache
└── test_api.py        # FastAPI endpoint contract tests
```
