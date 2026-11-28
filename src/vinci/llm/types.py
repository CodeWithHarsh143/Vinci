from __future__ import annotations
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ToolCall:
    """frozen means immutable after instense"""

    id: str
    name: str
    arguments: dict
    thought_signature: str | None = None


@dataclass(frozen=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class LLMRequest:
    """Request to the llm for task"""

    model: str
    messages: list[dict]
    tools: list[dict] | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    response_format: dict | None = None


@dataclass(frozen=True)
class LLMResponse:
    """Normalize response of llm model"""

    content: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: Usage | None = None
    finish_reason: str | None = None
    raw_model: str | None = None
