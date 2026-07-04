"""Tests for the TF-IDF document store and /index + /search API endpoints."""
from __future__ import annotations

import os

os.environ.setdefault("MOCK_LLM", "true")

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.main import _store, app
from src.core.store import TFIDFDocumentStore


# ---------------------------------------------------------------------------
# Unit tests — TFIDFDocumentStore
# ---------------------------------------------------------------------------


class TestTFIDFDocumentStore:
    def _make_store(self) -> TFIDFDocumentStore:
        return TFIDFDocumentStore()

    def test_empty_store_returns_no_results(self) -> None:
        store = self._make_store()
        assert store.search("payment terms") == []

    def test_add_increases_count(self) -> None:
        store = self._make_store()
        assert store.count == 0
        store.add("d1", "contract payment clause", {"document_type": "contract"})
        assert store.count == 1

    def test_exact_keyword_match_returns_result(self) -> None:
        store = self._make_store()
        store.add("d1", "payment terms and invoice due within 30 days", {"document_type": "invoice"})
        results = store.search("payment invoice")
        assert len(results) == 1
        assert results[0]["doc_id"] == "d1"
        assert results[0]["score"] > 0

    def test_higher_overlap_ranks_first(self) -> None:
        store = self._make_store()
        store.add("d1", "this document mentions payment once", {"document_type": "general"})
        store.add("d2", "payment payment payment due invoice payment terms", {"document_type": "invoice"})
        results = store.search("payment terms invoice")
        assert results[0]["doc_id"] == "d2"

    def test_irrelevant_query_returns_empty(self) -> None:
        store = self._make_store()
        store.add("d1", "weather forecast sunny tomorrow", {"document_type": "general"})
        results = store.search("neural network machine learning")
        assert results == []

    def test_top_k_limits_results(self) -> None:
        store = self._make_store()
        for i in range(10):
            store.add(f"d{i}", f"contract clause payment obligation {i}", {"document_type": "contract"})
        results = store.search("contract payment", top_k=3)
        assert len(results) <= 3

    def test_re_index_same_doc_id_replaces_entry(self) -> None:
        store = self._make_store()
        store.add("d1", "original payment terms document", {"document_type": "contract"})
        store.add("d1", "replacement warranty clause document", {"document_type": "contract"})
        assert store.count == 1
        results = store.search("warranty clause")
        assert len(results) == 1

    def test_list_all_returns_all_documents(self) -> None:
        store = self._make_store()
        store.add("a", "document alpha", {"document_type": "general"})
        store.add("b", "document beta", {"document_type": "general"})
        docs = store.list_all()
        ids = {d["doc_id"] for d in docs}
        assert ids == {"a", "b"}

    def test_preview_truncated_to_300_chars(self) -> None:
        store = self._make_store()
        long_text = "word " * 200  # 1000 chars
        store.add("d1", long_text, {"document_type": "general"})
        docs = store.list_all()
        assert len(docs[0]["preview"]) <= 300

    def test_analysis_fields_stored_correctly(self) -> None:
        store = self._make_store()
        analysis = {
            "document_type": "contract",
            "summary": ["Summary bullet one."],
            "risk_flags": [{"clause_id": "CL-1", "severity": "high", "reason": "Risk"}],
            "entities": {"parties": ["Acme Corp"]},
            "complexity_score": 0.75,
            "confidence": 0.90,
        }
        store.add("d1", "contract between acme corp and globex", analysis)
        docs = store.list_all()
        d = docs[0]
        assert d["summary"] == ["Summary bullet one."]
        assert d["complexity_score"] == 0.75
        assert d["confidence"] == 0.90


# ---------------------------------------------------------------------------
# API integration tests — /index and /search
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_store() -> TFIDFDocumentStore:
    """Reset the global store before each API test to avoid cross-test pollution."""
    _store._docs.clear()
    _store._tf.clear()
    _store._df.clear()
    return _store


@pytest.fixture
async def client() -> AsyncClient:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_index_endpoint_returns_doc_id(client: AsyncClient, fresh_store: TFIDFDocumentStore) -> None:
    resp = await client.post(
        "/index",
        json={"text": "Service agreement between Alpha Inc and Beta LLC for software consulting.", "document_type": "contract"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["indexed"] is True
    assert "doc_id" in body
    assert body["store_size"] == 1


@pytest.mark.asyncio
async def test_index_accepts_explicit_doc_id(client: AsyncClient, fresh_store: TFIDFDocumentStore) -> None:
    resp = await client.post(
        "/index",
        json={"text": "Invoice number 1042 issued to client for $2,500.", "doc_id": "inv-1042"},
    )
    assert resp.status_code == 200
    assert resp.json()["doc_id"] == "inv-1042"


@pytest.mark.asyncio
async def test_search_returns_relevant_document(client: AsyncClient, fresh_store: TFIDFDocumentStore) -> None:
    await client.post(
        "/index",
        json={"text": "Lease agreement covering monthly rent payment of $1,200 due on the first.", "doc_id": "lease-1"},
    )
    await client.post(
        "/index",
        json={"text": "Software license terms and intellectual property ownership clause.", "doc_id": "sw-1"},
    )

    resp = await client.get("/search", params={"q": "rent payment monthly"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["query"] == "rent payment monthly"
    assert body["total"] >= 1
    assert body["results"][0]["doc_id"] == "lease-1"


@pytest.mark.asyncio
async def test_search_empty_store_returns_zero_results(client: AsyncClient, fresh_store: TFIDFDocumentStore) -> None:
    resp = await client.get("/search", params={"q": "any query"})
    assert resp.status_code == 200
    assert resp.json()["total"] == 0


@pytest.mark.asyncio
async def test_search_top_k_respected(client: AsyncClient, fresh_store: TFIDFDocumentStore) -> None:
    for i in range(6):
        await client.post("/index", json={"text": f"Contract clause payment obligation number {i}"})
    resp = await client.get("/search", params={"q": "contract payment", "top_k": 3})
    assert resp.status_code == 200
    assert len(resp.json()["results"]) <= 3


@pytest.mark.asyncio
async def test_health_reflects_store_size(client: AsyncClient, fresh_store: TFIDFDocumentStore) -> None:
    await client.post("/index", json={"text": "Annual report for fiscal year 2024 showing revenue of $10M."})
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["indexed_documents"] == 1


@pytest.mark.asyncio
async def test_index_short_text_rejected(client: AsyncClient, fresh_store: TFIDFDocumentStore) -> None:
    resp = await client.post("/index", json={"text": "hi"})
    assert resp.status_code == 422
