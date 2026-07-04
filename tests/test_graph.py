"""Tests for the EntityKnowledgeGraph and /graph/* API endpoints."""
from __future__ import annotations

import os

os.environ.setdefault("MOCK_LLM", "true")

import pytest
from httpx import ASGITransport, AsyncClient

from src.api.main import _graph, _store, app
from src.core.graph import EntityKnowledgeGraph


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_ENTITIES_A = {
    "parties": ["Acme Corp", "Globex LLC"],
    "amounts": ["$5,000"],
    "dates": ["2025-01-15"],
}
_ENTITIES_B = {
    "parties": ["Acme Corp", "NovaTech Inc"],
    "amounts": ["$12,000"],
}
_ENTITIES_C = {
    "parties": ["Globex LLC"],
    "dates": ["2025-06-01"],
}


# ---------------------------------------------------------------------------
# Unit tests — EntityKnowledgeGraph
# ---------------------------------------------------------------------------


class TestEntityKnowledgeGraph:
    def _make_graph(self) -> EntityKnowledgeGraph:
        return EntityKnowledgeGraph()

    def test_empty_graph_stats(self) -> None:
        g = self._make_graph()
        s = g.stats
        assert s["entity_count"] == 0
        assert s["edge_count"] == 0
        assert s["document_count"] == 0

    def test_add_document_returns_node_count(self) -> None:
        g = self._make_graph()
        n = g.add_document("d1", _ENTITIES_A)
        # Acme Corp, Globex LLC, $5,000, 2025-01-15 → 4 unique entities
        assert n == 4

    def test_stats_after_add(self) -> None:
        g = self._make_graph()
        g.add_document("d1", _ENTITIES_A)
        s = g.stats
        assert s["entity_count"] == 4
        assert s["document_count"] == 1
        # 4 nodes → C(4,2)=6 edges
        assert s["edge_count"] == 6

    def test_get_entity_returns_node(self) -> None:
        g = self._make_graph()
        g.add_document("d1", _ENTITIES_A)
        node = g.get_entity("Acme Corp")
        assert node is not None
        assert node["entity"] == "Acme Corp"
        assert "d1" in node["doc_ids"]

    def test_get_entity_case_insensitive(self) -> None:
        g = self._make_graph()
        g.add_document("d1", _ENTITIES_A)
        assert g.get_entity("acme corp") is not None
        assert g.get_entity("ACME CORP") is not None

    def test_get_entity_unknown_returns_none(self) -> None:
        g = self._make_graph()
        assert g.get_entity("UnknownEntity") is None

    def test_related_entities_returned_for_co_occurrence(self) -> None:
        g = self._make_graph()
        g.add_document("d1", _ENTITIES_A)
        related = g.get_related("Acme Corp")
        names = [r["entity"] for r in related]
        assert "Globex LLC" in names

    def test_related_empty_for_unknown_entity(self) -> None:
        g = self._make_graph()
        assert g.get_related("ghost") == []

    def test_cross_document_co_occurrence_increases_edge_weight(self) -> None:
        g = self._make_graph()
        g.add_document("d1", _ENTITIES_A)  # Acme + Globex co-occur
        g.add_document("d2", _ENTITIES_B)  # Acme + NovaTech co-occur
        # Add another doc with Acme + Globex together again
        g.add_document("d3", {"parties": ["Acme Corp", "Globex LLC"]})
        related = g.get_related("Acme Corp")
        by_name = {r["entity"].lower(): r["weight"] for r in related}
        # Acme-Globex appeared in d1 and d3 → weight 2
        assert by_name.get("globex llc", 0) == 2

    def test_find_shared_documents(self) -> None:
        g = self._make_graph()
        g.add_document("d1", _ENTITIES_A)  # Acme + Globex
        g.add_document("d2", _ENTITIES_B)  # Acme + NovaTech (no Globex)
        shared = g.find_shared_documents("Acme Corp", "Globex LLC")
        assert "d1" in shared
        assert "d2" not in shared

    def test_find_shared_documents_no_overlap(self) -> None:
        g = self._make_graph()
        g.add_document("d1", {"parties": ["Alpha Inc"]})
        g.add_document("d2", {"parties": ["Beta Corp"]})
        shared = g.find_shared_documents("Alpha Inc", "Beta Corp")
        assert shared == []

    def test_list_entities_sorted_by_doc_frequency(self) -> None:
        g = self._make_graph()
        g.add_document("d1", _ENTITIES_A)  # Acme Corp appears here
        g.add_document("d2", _ENTITIES_B)  # Acme Corp appears here too
        g.add_document("d3", _ENTITIES_C)  # only Globex LLC
        entities = g.list_entities()
        # Acme Corp has doc_count=2, Globex LLC has doc_count=2, others have 1
        top_names = [e["entity"].lower() for e in entities[:2]]
        assert "acme corp" in top_names

    def test_re_index_document_replaces_old_entries(self) -> None:
        g = self._make_graph()
        g.add_document("d1", {"parties": ["OldParty"]})
        assert g.get_entity("OldParty") is not None
        g.add_document("d1", {"parties": ["NewParty"]})
        # old entity removed (no more docs), new entity present
        assert g.get_entity("OldParty") is None
        assert g.get_entity("NewParty") is not None

    def test_edge_count_consistent_with_document_reindex(self) -> None:
        g = self._make_graph()
        g.add_document("d1", {"parties": ["A", "B"]})
        before = g.stats["edge_count"]
        g.add_document("d1", {"parties": ["C", "D"]})
        # A-B edge removed, C-D edge added → edge count should stay the same
        assert g.stats["edge_count"] == before

    def test_entity_type_preserved(self) -> None:
        g = self._make_graph()
        g.add_document("d1", {"dates": ["2025-01-15"]})
        node = g.get_entity("2025-01-15")
        assert node is not None
        assert node["type"] == "dates"


# ---------------------------------------------------------------------------
# API integration tests — /graph/* endpoints
# ---------------------------------------------------------------------------


@pytest.fixture
def fresh_state():
    """Reset the global store and graph before each API test."""
    _store._docs.clear()
    _store._tf.clear()
    _store._df.clear()
    _graph._nodes.clear()
    _graph._edges.clear()
    _graph._doc_entities.clear()


@pytest.fixture
async def client() -> AsyncClient:
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        yield ac


@pytest.mark.asyncio
async def test_graph_stats_empty(client: AsyncClient, fresh_state) -> None:
    resp = await client.get("/graph/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["entity_count"] == 0
    assert body["edge_count"] == 0
    assert body["document_count"] == 0


@pytest.mark.asyncio
async def test_graph_stats_after_index(client: AsyncClient, fresh_state) -> None:
    await client.post(
        "/index",
        json={
            "text": "Service agreement between Acme Corp and Globex LLC for software services at $5,000 per month.",
            "document_type": "contract",
            "doc_id": "contract-1",
        },
    )
    resp = await client.get("/graph/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert body["document_count"] == 1
    assert body["entity_count"] >= 0  # mock LLM may produce empty entities


@pytest.mark.asyncio
async def test_graph_entity_not_found(client: AsyncClient, fresh_state) -> None:
    resp = await client.get("/graph/entity/Acme Corp")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_graph_related_not_found(client: AsyncClient, fresh_state) -> None:
    resp = await client.get("/graph/related", params={"entity": "GhostCorp"})
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_graph_shared_empty_returns_200(client: AsyncClient, fresh_state) -> None:
    resp = await client.get("/graph/shared", params={"entity_a": "Alpha", "entity_b": "Beta"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["shared_doc_ids"] == []
    assert body["entity_a"] == "Alpha"
    assert body["entity_b"] == "Beta"


@pytest.mark.asyncio
async def test_graph_stats_top_entities_structure(client: AsyncClient, fresh_state) -> None:
    resp = await client.get("/graph/stats")
    assert resp.status_code == 200
    body = resp.json()
    assert "top_entities" in body
    assert isinstance(body["top_entities"], list)
