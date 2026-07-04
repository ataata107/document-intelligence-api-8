from __future__ import annotations

import json

from src.core.state import PipelineState

from .base import BaseAgent

SYSTEM = """You are a document analysis expert. Given extracted data from a document,
produce an analysis with the following JSON structure:
{
  "risk_flags": [
    {"clause_id": "<id>", "severity": "high|medium|low", "reason": "<explanation>"}
  ],
  "summary_bullets": ["<point1>", "<point2>"],
  "sentiment": "favorable | neutral | unfavorable",
  "complexity_score": <0.0-1.0>,
  "action_items": ["<action1>", "<action2>"],
  "confidence": <0.0-1.0>
}
Return only the JSON object."""


class AnalyzerAgent(BaseAgent):
    name = "analyzer"
    description = "Identifies risk flags, summaries, and action items from extracted data."

    async def _execute(self, state: PipelineState) -> PipelineState:
        payload = json.dumps({
            "plan": state.plan,
            "extracted_data": state.extracted_data,
        })
        user = f"Analyze the following extracted document data:\n{payload}"
        raw = await self._llm(SYSTEM, user, max_tokens=1024)
        state.analysis = self._parse_json_block(raw)
        if not state.analysis:
            state.add_warning("Analyzer returned empty result.")
        return state

    def _build_mock(self, system: str, user: str) -> str:
        return json.dumps({
            "risk_flags": [
                {
                    "clause_id": "CL-002",
                    "severity": "medium",
                    "reason": "Short termination notice (60 days) may create operational risk.",
                }
            ],
            "summary_bullets": [
                "12-month service agreement between Acme Corp and Globex LLC.",
                "Monthly retainer of $5,000 with annual cap of $50,000.",
                "30-day payment terms; 60-day termination notice.",
            ],
            "sentiment": "neutral",
            "complexity_score": 0.42,
            "action_items": [
                "Legal review of termination clause CL-002.",
                "Finance to set up recurring $5,000/month ACH payment.",
            ],
            "confidence": 0.87,
        })
