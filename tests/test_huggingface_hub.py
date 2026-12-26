from types import SimpleNamespace

import pytest
from huggingface_hub import AsyncInferenceClient, InferenceClient

from ecologits import EcoLogits
from ecologits.tracers.utils import AsyncImpactsStream, ImpactsStream

HF_INFERENCE_MODEL_URL = (
    "https://api-inference.huggingface.co/models/"
    "meta-llama/Meta-Llama-3-8B-Instruct"
)


@pytest.mark.vcr
def test_huggingface_hub_chat(tracer_init):
    client = InferenceClient(model=HF_INFERENCE_MODEL_URL)
    response = client.chat_completion(
        messages=[{"role": "user", "content": "Hello World!"}],
        max_tokens=15
    )
    assert len(response.choices) > 0
    assert response.impacts.energy.value > 0


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_huggingface_hub_async_chat(tracer_init):
    client = AsyncInferenceClient(model=HF_INFERENCE_MODEL_URL)
    response = await client.chat_completion(
        messages=[{"role": "user", "content": "Hello World!"}],
        max_tokens=15
    )
    assert len(response.choices) > 0
    assert response.impacts.energy.value > 0


@pytest.mark.vcr
def test_huggingface_hub_stream_chat(tracer_init):
    client = InferenceClient(model=HF_INFERENCE_MODEL_URL)
    stream = client.chat_completion(
        messages=[{"role": "user", "content": "Hello World!"}],
        max_tokens=15,
        stream=True
    )
    assert isinstance(stream, ImpactsStream)
    for chunk in stream:
        assert chunk.impacts.energy.value > 0


@pytest.mark.vcr
@pytest.mark.asyncio
async def test_huggingface_hub_async_stream_chat(tracer_init):
    client = AsyncInferenceClient(model=HF_INFERENCE_MODEL_URL)
    stream = await client.chat_completion(
        messages=[{"role": "user", "content": "Hello World!"}],
        max_tokens=15,
        stream=True
    )
    assert isinstance(stream, AsyncImpactsStream)
    async for chunk in stream:
        assert chunk.impacts.energy.value > 0


TEXT_MESSAGE = {"role": "user", "content": "Hello World!"}
IMAGE_MESSAGE = {
    "role": "user",
    "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/image.png"}},
        {"type": "text", "text": "Hello World!"},
    ],
}
TOOL_CALL_MESSAGE = {
    "role": "assistant",
    "tool_calls": [{"id": "0", "type": "function", "function": {"name": "greet", "arguments": "{}"}}],
}

STREAM_CALLS = pytest.mark.parametrize(("args", "kwargs", "input_tokens"), [
    pytest.param(([TEXT_MESSAGE],), {}, 3, id="positional"),
    pytest.param((), {"messages": [IMAGE_MESSAGE]}, 3, id="image"),
    pytest.param((), {"messages": [TEXT_MESSAGE, TOOL_CALL_MESSAGE]}, 3, id="no-content"),
    pytest.param((), {"messages": [TEXT_MESSAGE, TOOL_CALL_MESSAGE | {"content": None}]}, 3, id="null-content"),
    pytest.param((), {"messages": [{"role": "user", "content": "a <|endoftext|> b"}]}, 8, id="special-token"),
])


@pytest.fixture
def recorded_input_tokens(tracer_init, monkeypatch):
    input_tokens = []
    telemetry = SimpleNamespace(record_request=lambda **kwargs: input_tokens.append(kwargs["input_tokens"]))
    monkeypatch.setattr(EcoLogits.config, "opentelemetry", telemetry)
    return input_tokens


@STREAM_CALLS
@pytest.mark.vcr
@pytest.mark.default_cassette("test_huggingface_hub_stream_chat.yaml")
def test_huggingface_hub_stream_chat_message_forms(recorded_input_tokens, args, kwargs, input_tokens):
    client = InferenceClient(model=HF_INFERENCE_MODEL_URL)
    chunks = list(client.chat_completion(*args, **kwargs, max_tokens=15, stream=True))
    assert chunks
    assert all(chunk.impacts.energy.value > 0 for chunk in chunks)
    assert recorded_input_tokens == [input_tokens]


@STREAM_CALLS
@pytest.mark.vcr
@pytest.mark.default_cassette("test_huggingface_hub_async_stream_chat.yaml")
@pytest.mark.asyncio
async def test_huggingface_hub_async_stream_chat_message_forms(recorded_input_tokens, args, kwargs, input_tokens):
    client = AsyncInferenceClient(model=HF_INFERENCE_MODEL_URL)
    stream = await client.chat_completion(*args, **kwargs, max_tokens=15, stream=True)
    chunks = [chunk async for chunk in stream]
    assert chunks
    assert all(chunk.impacts.energy.value > 0 for chunk in chunks)
    assert recorded_input_tokens == [input_tokens]
