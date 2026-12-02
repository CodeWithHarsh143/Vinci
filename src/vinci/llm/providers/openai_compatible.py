import asyncio
import json

from vinci.llm.errors import InvalidResponse, LLMError
from ..types import LLMRequest, LLMResponse, ToolCall, Usage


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
        raise NotImplementedError("provider error mapping is implemented in step 4C")
