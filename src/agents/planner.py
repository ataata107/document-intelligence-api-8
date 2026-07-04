from __future__ import annotations

import json

from src.core.state import PipelineState

from .base import BaseAgent

SYSTEM = """You are a document analysis planner. Given a document snippet and its type,
produce a JSON extraction plan with exactly these keys:
{
  "document_type": "<inferred type: contract | invoice | report | general>",
  "focus_areas": ["<area1>", "<area2>"],
  "entities_to_extract": ["<entity1>", "<entity2>"],
  "summary_style": "<bullet | paragraph>"
}
Return only the JSON object, no prose."""


class PlannerAgent(BaseAgent):
    name = "planner"
    description = "Infers document type and builds an extraction plan."

    async def _execute(self, state: PipelineState) -> PipelineState:
        snippet = state.document_text[:2000]
        user = f"Document type hint: {state.document_type}\n\nDocument:\n{snippet}"
        raw = await self._llm(SYSTEM, user, max_tokens=512)
        state.plan = self._parse_json_block(raw)
        if not state.plan:
            state.add_warning("Planner returned empty plan; using defaults.")
            state.plan = {
                "document_type": state.document_type,
                "focus_areas": ["content", "metadata"],
                "entities_to_extract": ["dates", "amounts", "parties"],
                "summary_style": "bullet",
            }
        return state

    def _build_mock(self, system: str, user: str) -> str:
        return json.dumps({
            "document_type": "contract",
            "focus_areas": ["parties", "obligations", "payment_terms"],
            "entities_to_extract": ["dates", "amounts", "parties", "clauses"],
            "summary_style": "bullet",
        })
