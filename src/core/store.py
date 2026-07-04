from __future__ import annotations

import math
import re
import threading
from collections import defaultdict
from typing import Any


class TFIDFDocumentStore:
    """
    Thread-safe, in-memory document store with TF-IDF cosine-similarity search.

    Designed to sit behind the /index and /search API endpoints, letting callers
    build up a corpus of analyzed documents and then retrieve the most relevant
    ones by natural-language query — a lightweight RAG retrieval layer that needs
    no external vector-database dependencies.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._docs: dict[str, dict[str, Any]] = {}
        self._tf: dict[str, dict[str, float]] = {}
        self._df: dict[str, int] = defaultdict(int)

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def add(self, doc_id: str, text: str, analysis: dict[str, Any]) -> None:
        terms = self._tokenize(text)
        tf = self._compute_tf(terms)
        record = {
            "doc_id": doc_id,
            "preview": text[:300].strip(),
            "document_type": analysis.get("document_type", "unknown"),
            "summary": analysis.get("summary", []),
            "risk_flags": analysis.get("risk_flags", []),
            "entities": analysis.get("entities", {}),
            "complexity_score": analysis.get("complexity_score", 0.0),
            "confidence": analysis.get("confidence", 0.0),
        }
        with self._lock:
            if doc_id in self._docs:
                # decrement df counts for the old document before replacing
                for term in self._tf[doc_id]:
                    self._df[term] = max(0, self._df[term] - 1)
            self._docs[doc_id] = record
            self._tf[doc_id] = tf
            for term in tf:
                self._df[term] += 1

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        with self._lock:
            if not self._docs:
                return []
            q_terms = self._tokenize(query)
            q_tf = self._compute_tf(q_terms)
            n = len(self._docs)
            scores: dict[str, float] = {}
            for doc_id, doc_tf in self._tf.items():
                scores[doc_id] = self._cosine_sim(q_tf, doc_tf, n)

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        results = []
        for doc_id, score in ranked:
            if score > 0.0:
                entry = dict(self._docs[doc_id])
                entry["score"] = round(score, 4)
                results.append(entry)
        return results

    @property
    def count(self) -> int:
        with self._lock:
            return len(self._docs)

    def list_all(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(d) for d in self._docs.values()]

    def get_doc(self, doc_id: str) -> dict[str, Any] | None:
        with self._lock:
            return dict(self._docs[doc_id]) if doc_id in self._docs else None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[a-z]{2,}", text.lower())

    @staticmethod
    def _compute_tf(terms: list[str]) -> dict[str, float]:
        n = len(terms) or 1
        counts: dict[str, int] = defaultdict(int)
        for t in terms:
            counts[t] += 1
        return {t: c / n for t, c in counts.items()}

    def _cosine_sim(
        self,
        vec_q: dict[str, float],
        vec_d: dict[str, float],
        n_docs: int,
    ) -> float:
        common = set(vec_q) & set(vec_d)
        if not common:
            return 0.0

        # Smoothed IDF (sklearn convention): log((1+n)/(1+df)) + 1
        # The +1 bias ensures idf >= 1 even when a term appears in every document,
        # which avoids zero-score results in small corpora (n_docs == 1).
        def idf(term: str) -> float:
            return math.log((1 + n_docs) / (1 + self._df.get(term, 0))) + 1.0

        dot = norm_q = norm_d = 0.0
        for term in common:
            dot += vec_q[term] * idf(term) * vec_d[term] * idf(term)

        for term, w in vec_q.items():
            norm_q += (w * idf(term)) ** 2

        for term, w in vec_d.items():
            norm_d += (w * idf(term)) ** 2

        denom = math.sqrt(norm_q) * math.sqrt(norm_d)
        return dot / denom if denom > 0 else 0.0
