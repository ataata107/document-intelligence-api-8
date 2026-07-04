from __future__ import annotations

import asyncio
import logging
from typing import Any

import anthropic

from src.core.config import settings

logger = logging.getLogger(__name__)

_SYSTEM = (
    "You are a precise document analyst. Answer the question using ONLY the provided "
    "context snippets. Cite which document(s) support each claim using their doc_id in brackets. "
    "If the context does not contain enough information, say so explicitly. "
    "Be concise and factual."
)


class AnswerSynthesizer:
    """
    Synthesizes a grounded natural-language answer from retrieved context documents.

    In mock mode (MOCK_LLM=true or no API key) returns a deterministic stub that
    extracts key points from document summaries.  In live mode sends the assembled
    context block to the configured Claude model.
    """

    def __init__(self) -> None:
        if settings.has_api_key and not settings.mock_llm:
            self._client: anthropic.Anthropic | None = anthropic.Anthropic(
                api_key=settings.anthropic_api_key
            )
        else:
            self._client = None

    async def synthesize(
        self,
        question: str,
        context_docs: list[dict[str, Any]],
    ) -> str:
        if self._client is None or settings.mock_llm:
            return self._mock_answer(question, context_docs)
        return await self._llm_answer(question, context_docs)

    # ------------------------------------------------------------------
    # Mock path
    # ------------------------------------------------------------------

    def _mock_answer(self, question: str, docs: list[dict[str, Any]]) -> str:
        if not docs:
            return "No relevant documents found in the index to answer this question."
        parts: list[str] = []
        for doc in docs[:3]:
            doc_id = doc.get("doc_id", "?")
            summaries = doc.get("summary", [])
            excerpt = summaries[0] if summaries else doc.get("preview", "")[:120]
            parts.append(f"[{doc_id}] {excerpt}")
        body = " | ".join(parts)
        return f"Based on {len(docs)} retrieved source(s): {body}"

    # ------------------------------------------------------------------
    # Live LLM path
    # ------------------------------------------------------------------

    async def _llm_answer(self, question: str, docs: list[dict[str, Any]]) -> str:
        context_block = self._build_context(docs)
        user_prompt = f"Context:\n{context_block}\n\nQuestion: {question}"
        for attempt in range(settings.max_retries):
            try:
                msg = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._client.messages.create(  # type: ignore[union-attr]
                        model=settings.model,
                        max_tokens=512,
                        system=_SYSTEM,
                        messages=[{"role": "user", "content": user_prompt}],
                    ),
                )
                return msg.content[0].text  # type: ignore[index]
            except anthropic.RateLimitError:
                if attempt < settings.max_retries - 1:
                    await asyncio.sleep(settings.retry_delay_seconds * (2**attempt))
                else:
                    raise
        raise RuntimeError("Answer synthesizer LLM call failed after retries")

    @staticmethod
    def _build_context(docs: list[dict[str, Any]]) -> str:
        lines: list[str] = []
        for doc in docs:
            doc_id = doc.get("doc_id", "?")
            preview = doc.get("preview", "")[:300]
            summaries = "; ".join(doc.get("summary", [])[:3])
            entity_strs = [
                f"{k}: {', '.join(v[:3])}"
                for k, v in list(doc.get("entities", {}).items())[:4]
            ]
            entities = " | ".join(entity_strs)
            lines.append(
                f"--- Document {doc_id} ---\n"
                f"Summary: {summaries}\n"
                f"Entities: {entities}\n"
                f"Preview: {preview}\n"
            )
        return "\n".join(lines)
