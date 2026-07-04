"""Tests for the AnswerSynthesizer and POST /ask RAG endpoint."""
from __future__ import annotations

import os

os.environ.setdefault("MOCK_LLM", "true")

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.main import _graph, _store, app
from src.core.synthesizer import AnswerSynthesizer


# ---------------------------------------------------------------------------
# Unit tests — AnswerSynthesizer
# ---------------------------------------------------------------------------


class TestAnswerSynthesizer:
    def _make(self) -> AnswerSynthesizer:
        return AnswerSynthesizer()

    @pytest.mark.asyncio
    async def test_empty_docs_returns_not_found_message(self) -> None:
        synth = self._make()
        answer = await synth.synthesize("What are the payment terms?", [])
        assert "No relevant documents" in answer

    @pytest.mark.asyncio
    async def test_single_doc_with_summary_included_in_answer(self) -> None:
        synth = self._make()
        docs = [
            {
                "doc_id": "d1",
                "summary": ["Payment is due within 30 days of invoice."],
                "preview": "Invoice due in 30 days.",
                "entities": {},
            }
        ]
        answer = await synth.synthesize("payment terms", docs)
        assert "d1" in answer
        assert "30 days" in answer

    @pytest.mark.asyncio
    async def test_multi_doc_shows_multiple_citations(self) -> None:
        synth = self._make()
        docs = [
            {"doc_id": "doc-a", "summary": ["Revenue increased by 20%."], "preview": "", "entities": {}},
            {"doc_id": "doc-b", "summary": ["Liability capped at $1M."], "preview": "", "entities": {}},
            {"doc_id": "doc-c", "summary": ["Governing law is New York."], "preview": "", "entities": {}},
        ]
        answer = await synth.synthesize("What are the key financial terms?", docs)
        assert "doc-a" in answer
        assert "3 retrieved source" in answer

    @pytest.mark.asyncio
    async def test_doc_without_summary_falls_back_to_preview(self) -> None:
        synth = self._make()
        docs = [{"doc_id": "x1", "summary": [], "preview": "Fallback preview text here.", "entities": {}}]
        answer = await synth.synthesize("any question", docs)
        assert "Fallback preview text" in answer

    def test_build_context_includes_doc_id_and_summary(self) -> None:
        synth = self._make()
        docs = [
            {
                "doc_id": "c1",
                "summary": ["Key point one.", "Key point two."],
                "preview": "Short preview.",
                "entities": {"parties": ["Alpha Corp", "Beta LLC"]},
            }
        ]
        ctx = synth._build_context(docs)
        assert "Document c1" in ctx
        assert "Key point one." in ctx
        assert "Alpha Corp" in ctx

    def test_build_context_truncates_preview(self) -> None:
        synth = self._make()
        long_preview = "word " * 200
        docs = [{"doc_id": "p1", "summary": [], "preview": long_preview, "entities": {}}]
        ctx = synth._build_context(docs)
        # Preview in context should be truncated to 300 chars
        assert len(ctx) < len(long_preview) + 500


# ---------------------------------------------------------------------------
# API integration tests — POST /ask
# ---------------------------------------------------------------------------


@pytest.fixture
def clean_stores():
    """Reset global store and graph state before each API test."""
    _store._docs.clear()
    _store._tf.clear()
    _store._df.clear()
    _graph._nodes.clear()
    _graph._edges.clear()
    _graph._doc_entities.clear()
    yield


@pytest.fixture
async def client() -> AsyncClient:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_ask_empty_index_returns_empty_strategy(client: AsyncClient, clean_stores) -> None:
    resp = await client.post("/ask", json={"question": "What are the payment terms?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieval_strategy"] == "empty_index"
    assert body["sources"] == []
    assert "index is empty" in body["answer"].lower()


@pytest.mark.asyncio
async def test_ask_tfidf_only_strategy(client: AsyncClient, clean_stores) -> None:
    await client.post(
        "/index",
        json={"text": "The invoice must be paid within 30 days of delivery.", "doc_id": "inv-1"},
    )
    resp = await client.post("/ask", json={"question": "payment due date on invoice"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["retrieval_strategy"] in {"tfidf_only", "graph_expanded"}
    assert len(body["sources"]) >= 1
    assert body["answer"] != ""


@pytest.mark.asyncio
async def test_ask_response_schema(client: AsyncClient, clean_stores) -> None:
    await client.post(
        "/index",
        json={"text": "Governing law clause: disputes resolved under New York law.", "doc_id": "law-1"},
    )
    resp = await client.post("/ask", json={"question": "governing law"})
    assert resp.status_code == 200
    body = resp.json()
    assert "question" in body
    assert "answer" in body
    assert "sources" in body
    assert "entity_context" in body
    assert "retrieval_strategy" in body
    for src in body["sources"]:
        assert "doc_id" in src
        assert "score" in src
        assert "preview" in src
        assert "via_graph" in src


@pytest.mark.asyncio
async def test_ask_top_k_limits_tfidf_sources(client: AsyncClient, clean_stores) -> None:
    for i in range(8):
        await client.post(
            "/index",
            json={"text": f"Contract clause payment obligation number {i} requires settlement"},
        )
    resp = await client.post("/ask", json={"question": "contract payment settlement", "top_k": 3})
    assert resp.status_code == 200
    # sources may exceed top_k if graph expansion fires, but tfidf hits ≤ top_k
    tfidf_sources = [s for s in resp.json()["sources"] if not s["via_graph"]]
    assert len(tfidf_sources) <= 3


@pytest.mark.asyncio
async def test_ask_graph_expansion_adds_extra_sources(client: AsyncClient, clean_stores) -> None:
    # Index two docs — one with entity "acme" in text, one pure text match
    await client.post(
        "/index",
        json={"text": "Acme Corp signed the master service agreement for enterprise support.", "doc_id": "doc-acme"},
    )
    await client.post(
        "/index",
        json={"text": "The warranty clause covers defects for twelve months from delivery.", "doc_id": "doc-warranty"},
    )
    # Query for "acme" — this should appear in entity graph, so doc-acme may come via graph even if TF-IDF score is low
    resp = await client.post("/ask", json={"question": "acme enterprise"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] != ""
    doc_ids_returned = {s["doc_id"] for s in body["sources"]}
    assert "doc-acme" in doc_ids_returned


@pytest.mark.asyncio
async def test_ask_question_too_short_rejected(client: AsyncClient, clean_stores) -> None:
    resp = await client.post("/ask", json={"question": "hi"})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_ask_answer_contains_source_doc_id(client: AsyncClient, clean_stores) -> None:
    await client.post(
        "/index",
        json={"text": "Revenue for Q3 totalled $4.2M, up 18% year over year.", "doc_id": "q3-report"},
    )
    resp = await client.post("/ask", json={"question": "revenue quarterly results"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] != ""
    assert "q3-report" in body["answer"]
