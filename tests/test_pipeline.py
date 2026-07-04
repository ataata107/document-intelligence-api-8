"""End-to-end tests for the multi-agent pipeline (mock-LLM mode)."""
from __future__ import annotations

import os

import pytest

os.environ.setdefault("MOCK_LLM", "true")

from src.core.pipeline import DocumentIntelligencePipeline
from src.core.state import PipelineState
from src.core.cache import TTLCache


SAMPLE_CONTRACT = """
SERVICE AGREEMENT

This Service Agreement ("Agreement") is entered into as of January 15, 2025,
between Acme Corp ("Client") and Globex LLC ("Provider").

1. SERVICES
Provider shall deliver software consulting services as outlined in Exhibit A.

2. PAYMENT
Client shall pay Provider $5,000 per month, not to exceed $50,000 annually.
Payment is due within 30 days of invoice receipt.

3. TERMINATION
Either party may terminate this Agreement with 60 days written notice.

4. CONFIDENTIALITY
Each party agrees to maintain the confidentiality of the other party's
proprietary information for a period of 3 years after termination.

IN WITNESS WHEREOF the parties have executed this Agreement.
"""


@pytest.mark.asyncio
async def test_pipeline_returns_all_keys():
    pipeline = DocumentIntelligencePipeline()
    result = await pipeline.run(SAMPLE_CONTRACT, document_type="contract")

    required_keys = {
        "document_type", "entities", "key_clauses", "metadata",
        "risk_flags", "summary", "sentiment", "complexity_score",
        "action_items", "confidence", "validation", "pipeline_trace",
    }
    assert required_keys.issubset(result.keys()), f"Missing keys: {required_keys - result.keys()}"


@pytest.mark.asyncio
async def test_pipeline_trace_has_four_agents():
    pipeline = DocumentIntelligencePipeline()
    result = await pipeline.run(SAMPLE_CONTRACT)
    trace = result["pipeline_trace"]["agent_steps"]
    agent_names = [s["agent"] for s in trace]
    assert agent_names == ["planner", "extractor", "analyzer", "validator"]


@pytest.mark.asyncio
async def test_pipeline_all_agents_succeed():
    pipeline = DocumentIntelligencePipeline()
    result = await pipeline.run(SAMPLE_CONTRACT)
    for step in result["pipeline_trace"]["agent_steps"]:
        assert step["success"] is True, f"Agent {step['agent']} failed"
    assert result["pipeline_trace"]["errors"] == []


@pytest.mark.asyncio
async def test_pipeline_cache_hit():
    pipeline = DocumentIntelligencePipeline()
    r1 = await pipeline.run(SAMPLE_CONTRACT, document_type="contract")
    r2 = await pipeline.run(SAMPLE_CONTRACT, document_type="contract")
    # both results should be identical (second is from cache)
    assert r1["document_type"] == r2["document_type"]
    assert r1["entities"] == r2["entities"]


@pytest.mark.asyncio
async def test_mock_extractor_has_entities():
    pipeline = DocumentIntelligencePipeline()
    result = await pipeline.run(SAMPLE_CONTRACT, document_type="contract")
    assert "entities" in result
    assert isinstance(result["entities"], dict)


@pytest.mark.asyncio
async def test_validation_result_present():
    pipeline = DocumentIntelligencePipeline()
    result = await pipeline.run(SAMPLE_CONTRACT)
    val = result["validation"]
    assert "is_consistent" in val
    assert "completeness_score" in val
    assert isinstance(val["completeness_score"], float)


def test_ttl_cache_set_and_get():
    cache = TTLCache(ttl_seconds=60)
    cache.set("k1", {"data": 42})
    hit, val = cache.get("k1")
    assert hit is True
    assert val == {"data": 42}


def test_ttl_cache_miss():
    cache = TTLCache(ttl_seconds=60)
    hit, val = cache.get("nonexistent")
    assert hit is False
    assert val is None


def test_ttl_cache_expiry():
    import time
    cache = TTLCache(ttl_seconds=0)
    cache.set("k", "value")
    time.sleep(0.01)
    hit, _ = cache.get("k")
    assert hit is False


def test_pipeline_state_error_tracking():
    state = PipelineState()
    assert not state.has_errors
    state.add_error("something went wrong")
    assert state.has_errors
    assert len(state.errors) == 1
