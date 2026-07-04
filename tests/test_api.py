"""FastAPI endpoint tests using httpx AsyncClient (mock-LLM mode)."""
from __future__ import annotations

import os

import pytest
from httpx import ASGITransport, AsyncClient

os.environ.setdefault("MOCK_LLM", "true")

from src.api.main import app


@pytest.mark.asyncio
async def test_health_endpoint():
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["llm_mode"] == "mock"


@pytest.mark.asyncio
async def test_analyze_endpoint_success():
    payload = {
        "text": (
            "This Service Agreement is entered into between Acme Corp and Globex LLC "
            "on January 15, 2025. Payment of $5,000/month is due within 30 days."
        ),
        "document_type": "contract",
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/analyze", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert "entities" in body
    assert "summary" in body
    assert "validation" in body
    assert "pipeline_trace" in body


@pytest.mark.asyncio
async def test_analyze_endpoint_short_text_rejected():
    payload = {"text": "hi", "document_type": "general"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/analyze", json=payload)
    assert resp.status_code == 422  # validation error


@pytest.mark.asyncio
async def test_analyze_endpoint_blank_text_rejected():
    payload = {"text": "    ", "document_type": "general"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/analyze", json=payload)
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_analyze_default_document_type():
    payload = {"text": "This is a detailed report on market trends for Q4 2025 enterprise software."}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/analyze", json=payload)
    assert resp.status_code == 200
