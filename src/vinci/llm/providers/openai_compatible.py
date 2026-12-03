import asyncio
import json

from openai import (
    APIConnectionError,
    APIError,
    APIResponseValidationError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    InternalServerError,
    PermissionDeniedError,
    RateLimitError,
)

from vinci.llm.errors import (
    AuthFailed,
    ContextWindowExceeded,
    InvalidResponse,
    LLMError,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    RequestRejected,
)
from ..types import LLMRequest, LLMResponse, ToolCall, Usage


_CONTEXT_WINDOW_MARKERS = (
    "context length",
    "context window",
    "maximum context",
    "maximum number of tokens",
    "input token count",
    "too many tokens",
    "input is too long",
    "prompt is too long",
    "reduce the length",
)


class OpenAICompatibleProvider:
    def __init__(self, sdk_client, provider_name: str = "openai-compatible") -> None:
        self.client = sdk_client
        self.name = provider_name

    async def complete(self, request: LLMRequest) -> LLMResponse:
        kwargs: dict = {
            "model": request.model,
            "messages": request.messages,
        }

        if request.max_tokens is not None:
            kwargs["max_tokens"] = request.max_tokens

        if request.temperature is not None:
            kwargs["temperature"] = request.temperature

        if request.tools is not None:
            kwargs["tools"] = request.tools

        if request.response_format is not None:
            kwargs["response_format"] = request.response_format

        try:
            response = await self.client.chat.completions.create(**kwargs)

        except asyncio.CancelledError:
            raise

        except LLMError:
            raise

        except Exception as exc:
            raise self._map_error(exc) from exc

        return self._parse_response(response)

    def _parse_response(self, response) -> LLMResponse:
        if not response.choices:
            raise InvalidResponse("provider returned no choices")

        choice = response.choices[0]
        message = choice.message
        tool_calls: list[ToolCall] = []

        for tool_call in getattr(message, "tool_calls", None) or []:
            try:
                arguments = json.loads(tool_call.function.arguments)

            except json.JSONDecodeError as exc:
                raise InvalidResponse(
                    "LLM returned invalid tool arguments "
                    f"for '{tool_call.function.name}'"
                ) from exc

            if not isinstance(arguments, dict):
                raise InvalidResponse(
                    "Tool arguments must be a JSON object "
                    f"for '{tool_call.function.name}'"
                )

            tool_calls.append(
                ToolCall(
                    id=tool_call.id,
                    name=tool_call.function.name,
                    arguments=arguments,
                    thought_signature=self._extract_thought_signature(tool_call),
                )
            )

        return LLMResponse(
            content=message.content,
            tool_calls=tool_calls,
            usage=self._parse_usage(getattr(response, "usage", None)),
            finish_reason=choice.finish_reason,
            raw_model=getattr(response, "model", None),
        )

    def _parse_usage(self, usage) -> Usage | None:
        if usage is None:
            return None

        return Usage(
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            total_tokens=usage.total_tokens,
        )

    def _extract_thought_signature(self, tool_call) -> str | None:
        return None

    def _map_error(self, exc: Exception) -> Exception:
        if isinstance(exc, LLMError):
            return exc

        message = str(exc) or type(exc).__name__

        if isinstance(exc, RateLimitError):
            return RateLimited(self.name, message)

        if isinstance(exc, (AuthenticationError, PermissionDeniedError)):
            return AuthFailed(self.name, message)

        if isinstance(exc, BadRequestError):
            if self._is_context_window_error(exc):
                return ContextWindowExceeded(f"{self.name}: {message}")
            return RequestRejected(f"{self.name}: {message}")

        if isinstance(exc, (APITimeoutError, APIConnectionError)):
            return ProviderUnavailable(self.name, message)

        if isinstance(exc, InternalServerError):
            return ProviderUnavailable(self.name, message)

        if isinstance(exc, APIResponseValidationError):
            return InvalidResponse(f"{self.name}: {message}")

        if isinstance(exc, APIStatusError):
            if exc.status_code >= 500 or exc.status_code == 408:
                return ProviderUnavailable(self.name, message)
            if exc.status_code == 429:
                return RateLimited(self.name, message)
            if exc.status_code in (401, 403):
                return AuthFailed(self.name, message)
            return RequestRejected(f"{self.name}: {message}")

        if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
            return ProviderUnavailable(self.name, message)

        if isinstance(exc, APIError):
            return ProviderError(self.name, message)

        return ProviderError(self.name, message)

    def _is_context_window_error(self, exc: BadRequestError) -> bool:
        text = f"{exc} {getattr(exc, 'body', '')}".lower()
        return any(marker in text for marker in _CONTEXT_WINDOW_MARKERS)
