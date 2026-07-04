from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any


class EntityKnowledgeGraph:
    """
    Thread-safe, in-memory knowledge graph built from entity co-occurrence across documents.

    Nodes are named entities (people, orgs, amounts, dates, etc.) extracted by the
    analysis pipeline.  Edges connect two entities that appear together in the same
    document — an edge weight is incremented each time they co-occur.  This lets
    callers traverse the graph to discover cross-document entity relationships without
    an external graph database.

    Typical workflow:
        graph.add_document("doc-1", {"parties": ["Acme", "Globex"], "amounts": ["$5,000"]})
        graph.get_entity("Acme")          # which docs, which co-entities
        graph.get_related("Acme", top_k=5) # highest-weight neighbours
        graph.find_shared_documents("Acme", "Globex")  # docs containing both
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # entity_name (lower) → {canonical: str, type: str, doc_ids: set[str]}
        self._nodes: dict[str, dict[str, Any]] = {}
        # frozenset({a, b}) → {weight: int, doc_ids: set[str]}
        self._edges: dict[frozenset, dict[str, Any]] = {}
        # doc_id → set of entity names (lower)
        self._doc_entities: dict[str, set[str]] = {}

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def add_document(self, doc_id: str, entities: dict[str, list[str]]) -> int:
        """
        Register all entities from one document analysis result into the graph.

        `entities` is the dict returned by the extractor agent, e.g.:
            {"parties": ["Acme Corp", "Globex"], "amounts": ["$5,000"], "dates": [...]}

        Returns the number of distinct entity nodes added or updated.
        """
        flat: list[tuple[str, str]] = []
        for entity_type, names in entities.items():
            for raw_name in names:
                key = _normalise(raw_name)
                if key:
                    flat.append((key, entity_type, raw_name))

        with self._lock:
            if doc_id in self._doc_entities:
                self._remove_doc(doc_id)

            doc_keys: set[str] = set()
            for key, etype, canonical in flat:
                if key not in self._nodes:
                    self._nodes[key] = {"canonical": canonical, "type": etype, "doc_ids": set()}
                self._nodes[key]["doc_ids"].add(doc_id)
                doc_keys.add(key)

            self._doc_entities[doc_id] = doc_keys

            # build/update co-occurrence edges
            keys = list(doc_keys)
            for i in range(len(keys)):
                for j in range(i + 1, len(keys)):
                    edge_key = frozenset({keys[i], keys[j]})
                    if edge_key not in self._edges:
                        self._edges[edge_key] = {"weight": 0, "doc_ids": set()}
                    self._edges[edge_key]["weight"] += 1
                    self._edges[edge_key]["doc_ids"].add(doc_id)

        return len(doc_keys)

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def get_entity(self, entity_name: str) -> dict[str, Any] | None:
        """
        Return metadata for a named entity, or None if unknown.

        Includes: canonical form, entity type, list of document IDs, and the
        top-10 co-occurring neighbours with their edge weights.
        """
        key = _normalise(entity_name)
        with self._lock:
            node = self._nodes.get(key)
            if node is None:
                return None
            neighbours = self._neighbours(key)
        return {
            "entity": node["canonical"],
            "type": node["type"],
            "document_count": len(node["doc_ids"]),
            "doc_ids": sorted(node["doc_ids"]),
            "related_entities": neighbours[:10],
        }

    def get_related(self, entity_name: str, top_k: int = 10) -> list[dict[str, Any]]:
        """Return the top-K highest-weight co-occurring entities."""
        key = _normalise(entity_name)
        with self._lock:
            if key not in self._nodes:
                return []
            neighbours = self._neighbours(key)
        return neighbours[:top_k]

    def find_shared_documents(self, entity_a: str, entity_b: str) -> list[str]:
        """Return doc IDs that contain both entities (intersection)."""
        ka, kb = _normalise(entity_a), _normalise(entity_b)
        with self._lock:
            edge = self._edges.get(frozenset({ka, kb}))
            if edge is None:
                return []
            return sorted(edge["doc_ids"])

    @property
    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entity_count": len(self._nodes),
                "edge_count": len(self._edges),
                "document_count": len(self._doc_entities),
            }

    def list_entities(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return up to `limit` entities sorted by document frequency descending."""
        with self._lock:
            items = [
                {
                    "entity": v["canonical"],
                    "type": v["type"],
                    "document_count": len(v["doc_ids"]),
                }
                for v in self._nodes.values()
            ]
        return sorted(items, key=lambda x: x["document_count"], reverse=True)[:limit]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _neighbours(self, key: str) -> list[dict[str, Any]]:
        """Must be called with self._lock held."""
        result: list[dict[str, Any]] = []
        for edge_key, edge_data in self._edges.items():
            if key in edge_key:
                other = next(k for k in edge_key if k != key)
                other_node = self._nodes.get(other)
                if other_node:
                    result.append(
                        {
                            "entity": other_node["canonical"],
                            "type": other_node["type"],
                            "weight": edge_data["weight"],
                            "shared_doc_ids": sorted(edge_data["doc_ids"]),
                        }
                    )
        return sorted(result, key=lambda x: x["weight"], reverse=True)

    def _remove_doc(self, doc_id: str) -> None:
        """Remove a document's contributions from nodes and edges. Lock must be held."""
        old_keys = self._doc_entities.pop(doc_id, set())
        for key in old_keys:
            node = self._nodes.get(key)
            if node:
                node["doc_ids"].discard(doc_id)
                if not node["doc_ids"]:
                    del self._nodes[key]
        for edge_key in list(self._edges):
            e = self._edges[edge_key]
            if doc_id in e["doc_ids"]:
                e["doc_ids"].discard(doc_id)
                e["weight"] = max(0, e["weight"] - 1)
                if not e["doc_ids"]:
                    del self._edges[edge_key]


def _normalise(name: str) -> str:
    return name.strip().lower()
