from vinci.llm.errors import LLMError
from ..types import LLMRequest, LLMResponse
import asyncio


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

    def _parse_response(self, response):
        raise NotImplementedError

    def _map_error(self, exc: Exception):
        raise NotImplementedError
