from types import SimpleNamespace

import pytest

from vinci.llm.errors import InvalidResponse
from vinci.llm.providers.openai_compatible import OpenAICompatibleProvider
from vinci.llm.types import LLMRequest, Usage


class FakeCompletions:
    def __init__(self, response):
        self.response = response
        self.kwargs = None

    async def create(self, **kwargs):
        self.kwargs = kwargs
        return self.response


class FakeClient:
    def __init__(self, response):
        self.chat = SimpleNamespace(completions=FakeCompletions(response))


def make_response(
    content="ok",
    tool_calls=None,
    usage=None,
    finish_reason="stop",
    model="test-model",
):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    return SimpleNamespace(choices=[choice], usage=usage, model=model)


def make_request(**overrides):
    fields = {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
    }
    fields.update(overrides)
    return LLMRequest(**fields)


@pytest.mark.asyncio
async def test_complete_sends_only_required_fields_by_default():
    fake = FakeClient(make_response())
    provider = OpenAICompatibleProvider(fake)

    await provider.complete(make_request())

    assert fake.chat.completions.kwargs == {
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
    }


@pytest.mark.asyncio
async def test_complete_sends_optional_fields_when_set():
    fake = FakeClient(make_response())
    provider = OpenAICompatibleProvider(fake)
    tools = [{"type": "function", "function": {"name": "search", "parameters": {}}}]

    await provider.complete(
        make_request(
            tools=tools,
            temperature=0.2,
            max_tokens=100,
            response_format={"type": "json_object"},
        )
    )

    kwargs = fake.chat.completions.kwargs
    assert kwargs["tools"] == tools
    assert kwargs["temperature"] == 0.2
    assert kwargs["max_tokens"] == 100
    assert kwargs["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_complete_parses_content_usage_and_metadata():
    usage = SimpleNamespace(prompt_tokens=3, completion_tokens=5, total_tokens=8)
    fake = FakeClient(
        make_response(
            content="hello",
            usage=usage,
            finish_reason="stop",
            model="m1",
        )
    )
    provider = OpenAICompatibleProvider(fake)

    result = await provider.complete(make_request())

    assert result.content == "hello"
    assert result.usage == Usage(prompt_tokens=3, completion_tokens=5, total_tokens=8)
    assert result.finish_reason == "stop"
    assert result.raw_model == "m1"


@pytest.mark.asyncio
async def test_complete_parses_tool_calls_and_null_content():
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="search", arguments='{"query": "vinci"}'),
        extra_content=None,
    )
    provider = OpenAICompatibleProvider(
        FakeClient(make_response(content=None, tool_calls=[tool_call]))
    )

    result = await provider.complete(make_request())

    assert result.content is None
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call.id == "call-1"
    assert call.name == "search"
    assert call.arguments == {"query": "vinci"}
    assert call.thought_signature is None


@pytest.mark.asyncio
async def test_complete_raises_on_empty_choices():
    response = SimpleNamespace(choices=[], usage=None, model="m")
    provider = OpenAICompatibleProvider(FakeClient(response))

    with pytest.raises(InvalidResponse):
        await provider.complete(make_request())


@pytest.mark.asyncio
async def test_complete_raises_on_invalid_tool_arguments():
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="search", arguments="not-json"),
        extra_content=None,
    )
    provider = OpenAICompatibleProvider(
        FakeClient(make_response(tool_calls=[tool_call]))
    )

    with pytest.raises(InvalidResponse):
        await provider.complete(make_request())


@pytest.mark.asyncio
async def test_complete_raises_when_tool_arguments_are_not_object():
    tool_call = SimpleNamespace(
        id="call-1",
        function=SimpleNamespace(name="search", arguments="[1, 2]"),
        extra_content=None,
    )
    provider = OpenAICompatibleProvider(
        FakeClient(make_response(tool_calls=[tool_call]))
    )

    with pytest.raises(InvalidResponse):
        await provider.complete(make_request())
