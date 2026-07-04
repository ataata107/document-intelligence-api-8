from __future__ import annotations

import asyncio
import logging
import time
from abc import ABC, abstractmethod
from typing import Any

import anthropic

from src.core.config import settings
from src.core.state import PipelineState

logger = logging.getLogger(__name__)


class BaseAgent(ABC):
    """Base class for all pipeline agents."""

    name: str = "base"
    description: str = ""

    def __init__(self) -> None:
        if settings.has_api_key and not settings.mock_llm:
            self._client: anthropic.Anthropic | None = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        else:
            self._client = None

    async def run(self, state: PipelineState) -> PipelineState:
        start = time.monotonic()
        success = True
        try:
            state = await self._execute(state)
        except Exception as exc:
            success = False
            state.add_error(f"[{self.name}] {exc}")
            logger.exception("Agent %s failed", self.name)
        finally:
            elapsed_ms = (time.monotonic() - start) * 1000
            state.record_agent(self.name, elapsed_ms, success)
        return state

    @abstractmethod
    async def _execute(self, state: PipelineState) -> PipelineState:
        ...

    async def _llm(self, system: str, user: str, max_tokens: int = 1024) -> str:
        """Call the LLM with retry logic, falling back to mock when no key available."""
        if self._client is None or settings.mock_llm:
            return await self._mock_response(system, user)

        for attempt in range(settings.max_retries):
            try:
                msg = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda: self._client.messages.create(  # type: ignore[union-attr]
                        model=settings.model,
                        max_tokens=max_tokens,
                        system=system,
                        messages=[{"role": "user", "content": user}],
                    ),
                )
                return msg.content[0].text  # type: ignore[index]
            except anthropic.RateLimitError:
                if attempt < settings.max_retries - 1:
                    await asyncio.sleep(settings.retry_delay_seconds * (2**attempt))
                else:
                    raise

        raise RuntimeError("LLM call failed after retries")

    async def _mock_response(self, system: str, user: str) -> str:
        """Deterministic stub used when no API key is configured."""
        await asyncio.sleep(0.01)  # simulate I/O
        return self._build_mock(system, user)

    def _build_mock(self, system: str, user: str) -> str:
        """Override in subclasses to return context-appropriate mock JSON."""
        return "{}"

    def _parse_json_block(self, text: str) -> dict[str, Any]:
        """Extract the first JSON object from an LLM response string."""
        import json
        import re

        # try to find a ```json ... ``` block first
        match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        raw = match.group(1) if match else text
        # fallback: find first { ... }
        if not match:
            brace = re.search(r"\{.*\}", raw, re.DOTALL)
            raw = brace.group(0) if brace else "{}"
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
