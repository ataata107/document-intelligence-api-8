from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class PipelineState:
    """Shared state threaded through every agent in the pipeline."""

    # Input
    document_text: str = ""
    document_type: str = "unknown"  # e.g. contract, invoice, report, general

    # Agent outputs (populated in order)
    plan: dict[str, Any] = field(default_factory=dict)
    extracted_data: dict[str, Any] = field(default_factory=dict)
    analysis: dict[str, Any] = field(default_factory=dict)
    validation_result: dict[str, Any] = field(default_factory=dict)

    # Final merged output
    final_output: dict[str, Any] = field(default_factory=dict)

    # Provenance
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    agent_trace: list[dict[str, Any]] = field(default_factory=list)

    def record_agent(self, name: str, duration_ms: float, success: bool) -> None:
        self.agent_trace.append({"agent": name, "duration_ms": round(duration_ms, 1), "success": success})

    def add_error(self, msg: str) -> None:
        self.errors.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    @property
    def has_errors(self) -> bool:
        return bool(self.errors)
