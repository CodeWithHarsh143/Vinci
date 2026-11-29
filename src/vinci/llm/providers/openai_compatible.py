from vinci.llm.errors import LLMError
from ..types import LLMRequest, LLMResponse, ToolCall, Usage
import asyncio
import json


class OpenAiCompatible:
    name: str = "open-ai"

    def __init__(self, sdk_client, provider_name: str | None = None) -> None:

        self.client = sdk_client
        if provider_name is not None:
            self.provider_name = provider_name

    async def complete(self, request: LLMRequest) -> LLMResponse:
        """Not Null Values"""
        try:
            kwargs = {"model": request.model, "message": request.messages}
            if request.max_tokens is not None:
                kwargs["max_tokens"] = request.max_tokens

            if request.temperature is not None:
                kwargs["temperature"] = request.temperature

            if request.tools is not None:
                kwargs["tools"] = request.tools

            if request.response_format is not None:
                kwargs["response_format"] = request.response_format

            response = await self.client.chat.completions.create(**kwargs)

            return self._parse_response(response)
        except asyncio.CancelledError:
            raise
        except LLMError:
            raise
        except Exception as exc:
            raise self._map_error(
                exc
            ) from exc  # because to identify this exc occured from which provider

    def _parse_response(self, response) -> LLMResponse:
        message = response.choices[0].message
        content: str = message.content
        tool_calls: list[ToolCall] = []

        for tool_call in message.tool_calls or []:
            try:
                arguments = json.loads(tool_call.function.arguments)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    "LLM returned invalid tool arguments "
                    f"for '{tool_call.function.name}'"
                ) from exc

            if not isinstance(arguments, dict):
                raise TypeError(
                    "Tool arguments must be a JSON object "
                    f"for '{tool_call.function.name}'"
                )

            thought_signature: str | None = None
            extra = getattr(tool_call, "extra_content", None)
            if isinstance(extra, dict):
                google = extra.get("google", {})
                if isinstance(google, dict):
                    thought_signature = google.get("thought_signature")

            tool_calls.append(
                ToolCall(
                    id=tool_call.id,
                    name=tool_call.function.name,
                    arguments=arguments,
                    thought_signature=thought_signature,
                )
            )
        usage: Usage = Usage(
            prompt_tokens=message.function.prompt_tokens,
            completion_tokens=message.function.completion_tokens,
            total_tokens=message.function.total_tokens,
        )

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=message.function.finish_reason,
            raw_model=message.function.raw_model,
        )

    def _map_error(self, exc: Exception):
        raise NotImplementedError
