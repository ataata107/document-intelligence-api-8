from __future__ import annotations

import json

from src.core.state import PipelineState

from .base import BaseAgent

SYSTEM = """You are a structured data extractor. Given a document and an extraction plan,
extract the requested entities and return a JSON object with these keys:
{
  "entities": {
    "<entity_type>": ["<value1>", "<value2>"]
  },
  "key_clauses": [
    {"id": "<clause_id>", "text": "<verbatim_clause>", "type": "<clause_type>"}
  ],
  "metadata": {
    "word_count": <int>,
    "language": "<lang_code>",
    "has_tables": <bool>,
    "has_signatures": <bool>
  }
}
Return only the JSON object."""


class ExtractorAgent(BaseAgent):
    name = "extractor"
    description = "Extracts entities, clauses, and metadata from the document."

    async def _execute(self, state: PipelineState) -> PipelineState:
        plan_json = json.dumps(state.plan)
        user = (
            f"Extraction plan:\n{plan_json}\n\n"
            f"Document:\n{state.document_text[:4000]}"
        )
        raw = await self._llm(SYSTEM, user, max_tokens=1536)
        state.extracted_data = self._parse_json_block(raw)
        if not state.extracted_data:
            state.add_warning("Extractor returned empty result.")
        return state

    def _build_mock(self, system: str, user: str) -> str:
        return json.dumps({
            "entities": {
                "dates": ["2025-01-15", "2025-12-31"],
                "amounts": ["$50,000", "$5,000/month"],
                "parties": ["Acme Corp", "Globex LLC"],
            },
            "key_clauses": [
                {
                    "id": "CL-001",
                    "text": "Payment shall be due within 30 days of invoice.",
                    "type": "payment_terms",
                },
                {
                    "id": "CL-002",
                    "text": "Either party may terminate this agreement with 60 days written notice.",
                    "type": "termination",
                },
            ],
            "metadata": {
                "word_count": 1247,
                "language": "en",
                "has_tables": False,
                "has_signatures": True,
            },
        })
