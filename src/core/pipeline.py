from __future__ import annotations

import logging
from typing import Any

from src.agents.analyzer import AnalyzerAgent
from src.agents.extractor import ExtractorAgent
from src.agents.planner import PlannerAgent
from src.agents.validator import ValidatorAgent
from src.core.cache import TTLCache
from src.core.config import settings
from src.core.state import PipelineState

logger = logging.getLogger(__name__)

_cache = TTLCache(ttl_seconds=settings.cache_ttl_seconds)


class DocumentIntelligencePipeline:
    """
    Sequential multi-agent pipeline:
      Planner → Extractor → Analyzer → Validator → merge output
    """

    def __init__(self) -> None:
        self._agents = [
            PlannerAgent(),
            ExtractorAgent(),
            AnalyzerAgent(),
            ValidatorAgent(),
        ]

    async def run(self, document_text: str, document_type: str = "unknown") -> dict[str, Any]:
        cache_key = _cache.make_key(document_text, document_type)
        hit, cached = _cache.get(cache_key)
        if hit:
            logger.info("Cache hit for document (key=%s)", cache_key[:8])
            return cached  # type: ignore[return-value]

        state = PipelineState(document_text=document_text, document_type=document_type)

        for agent in self._agents:
            if state.has_errors:
                logger.warning("Stopping pipeline early due to errors before %s", agent.name)
                break
            logger.info("Running agent: %s", agent.name)
            state = await agent.run(state)

        result = self._merge_output(state)
        _cache.set(cache_key, result)
        return result

    @staticmethod
    def _merge_output(state: PipelineState) -> dict[str, Any]:
        return {
            "document_type": state.plan.get("document_type", state.document_type),
            "entities": state.extracted_data.get("entities", {}),
            "key_clauses": state.extracted_data.get("key_clauses", []),
            "metadata": state.extracted_data.get("metadata", {}),
            "risk_flags": state.analysis.get("risk_flags", []),
            "summary": state.analysis.get("summary_bullets", []),
            "sentiment": state.analysis.get("sentiment", "unknown"),
            "complexity_score": state.analysis.get("complexity_score", 0.0),
            "action_items": state.analysis.get("action_items", []),
            "confidence": state.analysis.get("confidence", 0.0),
            "validation": {
                "is_consistent": state.validation_result.get("is_consistent", False),
                "completeness_score": state.validation_result.get("completeness_score", 0.0),
                "overall_quality": state.validation_result.get("overall_quality", "unknown"),
                "missing_fields": state.validation_result.get("missing_fields", []),
                "validated_entities": state.validation_result.get("validated_entities", {}),
            },
            "pipeline_trace": {
                "agent_steps": state.agent_trace,
                "errors": state.errors,
                "warnings": state.warnings,
            },
        }
