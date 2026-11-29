from typing import Protocol
from .types import LLMRequest, LLMResponse


class LLMProvider(Protocol):
    name: str

    async def complete(self, request: LLMRequest) -> LLMResponse:
        "return LLMResponse or LLMError subclass"
