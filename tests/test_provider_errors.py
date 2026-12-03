from types import SimpleNamespace

import httpx2
import openai
import pytest

from vinci.llm.errors import (
    AuthFailed,
    ContextWindowExceeded,
    InvalidResponse,
    ProviderError,
    ProviderUnavailable,
    RateLimited,
    RequestRejected,
)
from vinci.llm.providers.openai_compatible import OpenAICompatibleProvider
from vinci.llm.types import LLMRequest


def make_request():
    return httpx2.Request("POST", "https://example.com/v1/chat/completions")


def status_error(cls, status_code, message="boom", body=None):
    response = httpx2.Response(status_code, request=make_request())
    return cls(message, response=response, body=body)


@pytest.fixture
def provider():
    return OpenAICompatibleProvider(object(), provider_name="test-provider")


def test_rate_limit_maps_to_rate_limited(provider):
    mapped = provider._map_error(status_error(openai.RateLimitError, 429))

    assert isinstance(mapped, RateLimited)
    assert mapped.retryable is True
    assert mapped.provider == "test-provider"


def test_authentication_error_maps_to_auth_failed(provider):
    mapped = provider._map_error(status_error(openai.AuthenticationError, 401))

    assert isinstance(mapped, AuthFailed)
    assert mapped.retryable is False


def test_permission_denied_maps_to_auth_failed(provider):
    mapped = provider._map_error(status_error(openai.PermissionDeniedError, 403))

    assert isinstance(mapped, AuthFailed)


def test_bad_request_maps_to_request_rejected(provider):
    mapped = provider._map_error(status_error(openai.BadRequestError, 400))

    assert isinstance(mapped, RequestRejected)
    assert mapped.retryable is False


def test_context_length_message_maps_to_context_window_exceeded(provider):
    exc = status_error(
        openai.BadRequestError,
        400,
        message=(
            "This model's maximum context length is 128000 tokens. "
            "However, your messages resulted in 130000 tokens."
        ),
    )

    mapped = provider._map_error(exc)

    assert isinstance(mapped, ContextWindowExceeded)
    assert mapped.retryable is False


def test_context_marker_in_body_maps_to_context_window_exceeded(provider):
    exc = status_error(
        openai.BadRequestError,
        400,
        body={
            "message": (
                "The input token count (999) exceeds the maximum number "
                "of tokens allowed (100)."
            )
        },
    )

    mapped = provider._map_error(exc)

    assert isinstance(mapped, ContextWindowExceeded)


def test_timeout_maps_to_provider_unavailable(provider):
    mapped = provider._map_error(openai.APITimeoutError(request=make_request()))

    assert isinstance(mapped, ProviderUnavailable)
    assert mapped.retryable is True


def test_connection_error_maps_to_provider_unavailable(provider):
    mapped = provider._map_error(openai.APIConnectionError(request=make_request()))

    assert isinstance(mapped, ProviderUnavailable)


def test_internal_server_error_maps_to_provider_unavailable(provider):
    mapped = provider._map_error(status_error(openai.InternalServerError, 500))

    assert isinstance(mapped, ProviderUnavailable)


def test_generic_5xx_status_maps_to_provider_unavailable(provider):
    mapped = provider._map_error(status_error(openai.APIStatusError, 503))

    assert isinstance(mapped, ProviderUnavailable)


def test_generic_4xx_status_maps_to_request_rejected(provider):
    mapped = provider._map_error(status_error(openai.APIStatusError, 404))

    assert isinstance(mapped, RequestRejected)


def test_response_validation_error_maps_to_invalid_response(provider):
    response = httpx2.Response(200, request=make_request())
    exc = openai.APIResponseValidationError(response=response, body=None)

    mapped = provider._map_error(exc)

    assert isinstance(mapped, InvalidResponse)
    assert mapped.retryable is True


def test_generic_api_error_maps_to_provider_error(provider):
    exc = openai.APIError("bad api response", request=make_request(), body=None)

    mapped = provider._map_error(exc)

    assert isinstance(mapped, ProviderError)
    assert mapped.retryable is False


def test_builtin_connection_error_maps_to_provider_unavailable(provider):
    mapped = provider._map_error(ConnectionError("network down"))

    assert isinstance(mapped, ProviderUnavailable)


class RaisingCompletions:
    def __init__(self, exc):
        self.exc = exc

    async def create(self, **kwargs):
        raise self.exc


class RaisingClient:
    def __init__(self, exc):
        self.chat = SimpleNamespace(completions=RaisingCompletions(exc))


@pytest.mark.asyncio
async def test_complete_maps_sdk_exception():
    exc = status_error(openai.RateLimitError, 429)
    provider = OpenAICompatibleProvider(
        RaisingClient(exc), provider_name="test-provider"
    )

    with pytest.raises(RateLimited) as raised:
        await provider.complete(LLMRequest(model="m", messages=[]))

    assert raised.value.__cause__ is exc
