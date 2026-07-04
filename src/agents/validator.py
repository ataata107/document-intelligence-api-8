from __future__ import annotations

import json

from src.core.state import PipelineState

from .base import BaseAgent

SYSTEM = """You are a document validation specialist. Cross-check extracted entities and analysis
for internal consistency and completeness. Return a JSON object:
{
  "is_consistent": <bool>,
  "inconsistencies": [
    {"field": "<field>", "issue": "<description>", "severity": "high|medium|low"}
  ],
  "completeness_score": <0.0-1.0>,
  "missing_fields": ["<field1>"],
  "overall_quality": "high | medium | low",
  "validated_entities": {
    "<entity_type>": ["<normalized_value>"]
  }
}
Return only the JSON object."""


class ValidatorAgent(BaseAgent):
    name = "validator"
    description = "Cross-validates extracted data for consistency and completeness."

    async def _execute(self, state: PipelineState) -> PipelineState:
        payload = json.dumps({
            "plan": state.plan,
            "extracted_data": state.extracted_data,
            "analysis": state.analysis,
        })
        user = f"Validate and cross-check the following document intelligence data:\n{payload}"
        raw = await self._llm(SYSTEM, user, max_tokens=1024)
        state.validation_result = self._parse_json_block(raw)
        if not state.validation_result:
            state.add_warning("Validator returned empty result.")
        return state

    def _build_mock(self, system: str, user: str) -> str:
        return json.dumps({
            "is_consistent": True,
            "inconsistencies": [],
            "completeness_score": 0.91,
            "missing_fields": ["governing_law"],
            "overall_quality": "high",
            "validated_entities": {
                "dates": ["2025-01-15", "2025-12-31"],
                "amounts": ["50000.00 USD", "5000.00 USD/month"],
                "parties": ["Acme Corp", "Globex LLC"],
            },
        })
