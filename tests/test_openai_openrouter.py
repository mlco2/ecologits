import json
from typing import Optional

import pytest
from openai import AsyncOpenAI, OpenAI
from openai.resources.chat.completions import Completions

from ecologits import EcoLogits
from ecologits.model_repository import models
from ecologits.tracers import openai_tracer
from tests.sdk_http import sdk_httpx

httpx = sdk_httpx("openai")

USAGE_CHAT = {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8}
USAGE_RESPONSES = {
    "input_tokens": 5,
    "output_tokens": 3,
    "total_tokens": 8,
    "input_tokens_details": {"cached_tokens": 0},
    "output_tokens_details": {"reasoning_tokens": 0},
}


def _chat(model: str) -> dict:
    return {
        "id": "chatcmpl-1", "object": "chat.completion", "created": 0, "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"text": "Hi"}'},
                     "finish_reason": "stop"}],
        "usage": USAGE_CHAT,
    }


def _chat_chunks(model: str) -> list[dict]:
    base = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 0, "model": model}
    return [
        {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Hi"}, "finish_reason": None}]},
        {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]


def _response(model: str) -> dict:
    return {
        "id": "resp_1", "object": "response", "created_at": 0, "model": model, "status": "completed",
        "output": [{
            "type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": "Hi", "annotations": []}],
        }],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [], "usage": USAGE_RESPONSES,
    }


def _sse(events: list[tuple[str, dict]], done: bool) -> bytes:
    body = "".join(
        (f"event: {name}\n" if name else "") + f"data: {json.dumps(data)}\n\n" for name, data in events
    )
    return (body + ("data: [DONE]\n\n" if done else "")).encode()


def _handler(response_model: str):
    def handle(request: httpx.Request) -> httpx.Response:
        stream = json.loads(request.content).get("stream", False)
        if request.url.path.endswith("/chat/completions"):
            if stream:
                return httpx.Response(200, content=_sse([("", c) for c in _chat_chunks(response_model)], done=True),
                                      headers={"content-type": "text/event-stream"})
            return httpx.Response(200, json=_chat(response_model))
        if stream:
            completed = {"type": "response.completed", "sequence_number": 0, "response": _response(response_model)}
            return httpx.Response(200, content=_sse([("response.completed", completed)], done=False),
                                  headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json=_response(response_model))
    return handle


async def _call(kind: str, base_url: str, response_model: str, requested_model: Optional[str]):
    """Make one call through the real OpenAI SDK and return the final object carrying impacts."""
    transport = httpx.MockTransport(_handler(response_model))
    sync = OpenAI(api_key="test", base_url=base_url, http_client=httpx.Client(transport=transport))
    aio = AsyncOpenAI(api_key="test", base_url=base_url, http_client=httpx.AsyncClient(transport=transport))
    model = {} if requested_model is None else {"model": requested_model}
    chat = {**model, "messages": [{"role": "user", "content": "Hello World!"}]}
    responses = {**model, "input": "Hello World!"}
    if kind == "chat":
        return sync.chat.completions.create(**chat)
    if kind == "chat_stream":
        return list(sync.chat.completions.create(**chat, stream=True))[-1]
    if kind == "async_chat":
        return await aio.chat.completions.create(**chat)
    if kind == "async_chat_stream":
        stream = await aio.chat.completions.create(**chat, stream=True)
        return [chunk async for chunk in stream][-1]
    if kind == "responses":
        return sync.responses.create(**responses)
    if kind == "responses_stream":
        return list(sync.responses.create(**responses, stream=True))[-1]
    if kind == "async_responses":
        return await aio.responses.create(**responses)
    if kind == "async_responses_stream":
        stream = await aio.responses.create(**responses, stream=True)
        return [event async for event in stream][-1]
    if kind == "responses_parse":
        return sync.responses.parse(**responses)
    if kind == "async_responses_parse":
        return await aio.responses.parse(**responses)
    if kind == "chat_parse":
        return sync.chat.completions.parse(**chat)
    if kind == "async_chat_parse":
        return await aio.chat.completions.parse(**chat)
    raise AssertionError(kind)


ALL_KINDS = [
    "chat", "chat_stream", "async_chat", "async_chat_stream",
    "responses", "responses_stream", "async_responses", "async_responses_stream",
    "responses_parse", "async_responses_parse",
]


@pytest.fixture
def llm_calls(monkeypatch):
    calls = []
    real_llm_impacts = openai_tracer._llm_impacts

    def spy(**kwargs):
        calls.append((kwargs["provider"], kwargs["model_name"], kwargs["electricity_mix_zone"]))
        return real_llm_impacts(**kwargs)

    monkeypatch.setattr(openai_tracer, "_llm_impacts", spy)
    return calls


def test_registry_preconditions():
    assert models.find_model("openai", "gpt-4o") is not None
    assert models.find_model("openai", "gpt-4o-mini") is not None
    assert models.find_model("anthropic", "claude-sonnet-4.5") is None
    assert models.find_model("anthropic", "claude-sonnet-4-5") is not None
    assert models.find_model("google_genai", "gemini-2.5-pro") is not None
    assert models.find_model("mistralai", "mistral-medium-3.5") is not None
    assert models.find_model("cohere", "command-a-03-2025") is not None
    assert models.find_model("openai", "gpt-4o-mini:free") is None
    assert models.find_model("openai", "anthropic/claude-sonnet-4.5") is None
    assert models.find_model("anthropic", "claude-sonnet-4.5-unknown") is None


def test_openai_client_exposes_base_url_host():
    for base_url, expected_host in [
        ("https://openrouter.ai/api/v1", "openrouter.ai"),
        ("https://eu.openrouter.ai/api/v1", "eu.openrouter.ai"),
        ("https://us.openrouter.ai/api/v1", "us.openrouter.ai"),
    ]:
        sync = OpenAI(api_key="test", base_url=base_url)
        aio = AsyncOpenAI(api_key="test", base_url=base_url)
        assert sync.chat.completions._client.base_url.host == expected_host
        assert sync.responses._client.base_url.host == expected_host
        assert aio.chat.completions._client.base_url.host == expected_host
        assert aio.responses._client.base_url.host == expected_host


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ALL_KINDS)
async def test_openrouter_model_resolution_all_paths(tracer_init, llm_calls, kind):
    result = await _call(kind, "https://eu.openrouter.ai/api/v1", "anthropic/claude-sonnet-4.5", "openrouter/auto")

    assert llm_calls and set(llm_calls) == {("anthropic", "claude-sonnet-4-5", "EEE")}
    assert result.impacts.energy is not None
    assert getattr(result, "response", result).model == "anthropic/claude-sonnet-4.5"


@pytest.mark.asyncio
@pytest.mark.parametrize("response_model,requested_model,expected", [
    ("openai/gpt-4o", "openai/gpt-4o", ("openai", "gpt-4o")),
    ("openai/gpt-4o:exacto", "openai/gpt-4o:exacto", ("openai", "gpt-4o")),
    ("anthropic/claude-sonnet-4.5", "anthropic/claude-sonnet-4.5", ("anthropic", "claude-sonnet-4-5")),
    ("anthropic/claude-sonnet-4.5:free", "anthropic/claude-sonnet-4.5:free", ("anthropic", "claude-sonnet-4-5")),
    ("google/gemini-2.5-pro", "google/gemini-2.5-pro", ("google_genai", "gemini-2.5-pro")),
    ("mistralai/mistral-medium-3.5", "mistralai/mistral-medium-3.5", ("mistralai", "mistral-medium-3.5")),
    ("mistralai/mistral-medium-3.5:batch", "mistralai/mistral-medium-3.5:batch", ("mistralai", "mistral-medium-3.5")),
    ("cohere/command-a-03-2025", "cohere/command-a-03-2025", ("cohere", "command-a-03-2025")),
    # Unregistered response id falls back to registered requested vendor/model id.
    ("anthropic/claude-sonnet-4.5-unknown", "anthropic/claude-sonnet-4.5", ("anthropic", "claude-sonnet-4-5")),
    # Unregistered vendors and non-vendor/model ids stay unregistered.
    ("qwen/qwen3.6-flash", "qwen/qwen3.6-flash", ("openai", "qwen/qwen3.6-flash")),
    ("qwen/qwen3.6-flash", "openrouter/auto", ("openai", "qwen/qwen3.6-flash")),
    ("gpt-4o-mini:free", "gpt-4o-mini:free", ("openai", "gpt-4o-mini:free")),
])
async def test_openrouter_vendor_prefix_and_suffix_rules(tracer_init, llm_calls, response_model, requested_model,
                                                         expected):
    result = await _call("chat", "https://openrouter.ai/api/v1", response_model, requested_model)

    assert llm_calls == [(*expected, None)]
    assert result.model == response_model
    if expected[0] == "openai" and expected[1] != "gpt-4o":
        assert [e.code for e in result.impacts.errors] == ["model-not-registered"]
    else:
        assert result.impacts.energy is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url,expected_zone", [
    ("https://openrouter.ai/api/v1", None),
    ("https://eu.openrouter.ai/api/v1", "EEE"),
    ("https://us.openrouter.ai/api/v1", "USA"),
    ("https://EU.OpenRouter.AI:443/api/v1", "EEE"),
    ("https://api.openai.com/v1", None),
    ("http://localhost:8000/v1", None),
    ("https://not-openrouter.ai/api/v1", None),
    ("https://eu.openrouter.ai.evil.com/api/v1", None),
    ("https://foo.eu.openrouter.ai/api/v1", None),
])
async def test_openrouter_host_zone_mapping(tracer_init, llm_calls, base_url, expected_zone):
    result = await _call("chat", base_url, "openai/gpt-4o", "openai/gpt-4o")

    assert llm_calls == [("openai", "gpt-4o", expected_zone)]
    assert result.impacts.energy is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", ["https://eu.openrouter.ai/api/v1", "https://us.openrouter.ai/api/v1"])
async def test_explicit_zone_config_overrides_openrouter_host(tracer_init, llm_calls, monkeypatch, base_url):
    monkeypatch.setattr(EcoLogits.config, "electricity_mix_zone", "FRA")

    result = await _call("chat", base_url, "openai/gpt-4o", "openai/gpt-4o")

    assert llm_calls == [("openai", "gpt-4o", "FRA")]
    assert result.impacts.energy is not None


@pytest.mark.asyncio
@pytest.mark.parametrize("base_url", ["https://api.openai.com/v1", "http://localhost:8000/v1"])
async def test_non_openrouter_hosts_unchanged(tracer_init, llm_calls, base_url):
    ok = await _call("chat", base_url, "gpt-4o-mini", "gpt-4o-mini")
    unknown = await _call("chat", base_url, "unknown-model-a", "unknown-model-a")

    assert llm_calls == [
        ("openai", "gpt-4o-mini", None),
        ("openai", "unknown-model-a", None),
    ]
    assert ok.impacts.energy is not None
    assert [e.code for e in unknown.impacts.errors] == ["model-not-registered"]


@pytest.mark.asyncio
@pytest.mark.skipif(not hasattr(Completions, "parse"), reason="`chat.completions.parse` is beta-only")
@pytest.mark.parametrize("kind", ["chat_parse", "async_chat_parse"])
async def test_openrouter_chat_parse_paths(tracer_init, llm_calls, kind):
    result = await _call(kind, "https://us.openrouter.ai/api/v1", "google/gemini-2.5-pro", "google/gemini-2.5-pro")

    assert llm_calls == [("google_genai", "gemini-2.5-pro", "USA")]
    assert result.impacts.energy is not None


@pytest.mark.asyncio
async def test_openrouter_records_resolved_provider_and_model_in_otel(tracer_init, monkeypatch):
    recorded = []

    class Recorder:
        def record_request(self, **kwargs):
            recorded.append((kwargs["provider"], kwargs["model"]))

    monkeypatch.setattr(EcoLogits.config, "opentelemetry", Recorder())
    result = await _call("chat", "https://eu.openrouter.ai/api/v1", "anthropic/claude-sonnet-4.5", "openrouter/auto")

    assert recorded == [("anthropic", "claude-sonnet-4-5")]
    assert result.impacts.energy is not None
