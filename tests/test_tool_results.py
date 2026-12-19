import asyncio
import json
import logging
from collections.abc import AsyncIterator, Callable
from typing import Any, cast

import httpx
import pytest
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from zipcoil import Agent, AsyncAgent, ToolResult, ToolResultEvent, tool
from zipcoil.types import JSONValue


def _tool_call(call_id: str, name: str, arguments: str = "{}") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _response(calls: list[dict[str, Any]], stream: bool, tool_turn: bool) -> httpx.Response:
    reason = "tool_calls" if tool_turn else "stop"
    if stream:
        delta: dict[str, Any] = {"role": "assistant"}
        if tool_turn:
            delta["tool_calls"] = [{"index": index, **call} for index, call in enumerate(calls)]
        else:
            delta["content"] = "Done"
        payload = {
            "id": "completion_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "gpt-4o",
            "choices": [{"index": 0, "delta": delta, "finish_reason": reason}],
        }
        content = f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=content)

    message: dict[str, Any] = {"role": "assistant", "content": None if tool_turn else "Done"}
    if tool_turn:
        message["tool_calls"] = calls
    payload = {
        "id": "completion_1",
        "object": "chat.completion",
        "created": 0,
        "model": "gpt-4o",
        "choices": [{"index": 0, "message": message, "finish_reason": reason}],
    }
    return httpx.Response(200, json=payload)


def _transport(
    calls: list[dict[str, Any]],
    requests: list[dict[str, Any]],
    before_reply: Callable[[dict[str, Any]], None] | None = None,
) -> httpx.MockTransport:
    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        tool_turn = len(requests) == 1
        if not tool_turn and before_reply is not None:
            before_reply(body)
        return _response(calls, body.get("stream", False), tool_turn)

    return httpx.MockTransport(respond)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("observe", [False, True])
async def test_async_tool_results_keep_metadata_out_of_model_messages(stream: bool, observe: bool) -> None:
    events: list[ToolResultEvent] = []
    requests: list[dict[str, Any]] = []
    image_url = "/images/generated-1"

    @tool
    def add(a: int, b: int) -> int:
        return a + b

    @tool
    def legacy_payload() -> dict[str, str]:
        return {"content": "legacy", "data": "legacy-data"}

    @tool
    async def create_image() -> ToolResult:
        return ToolResult("Created image.", {"image_url": image_url, "details": {"count": 1}})

    async def observe_result(event: ToolResultEvent) -> None:
        events.append(event)

    def before_reply(body: dict[str, Any]) -> None:
        assert len(events) == (3 if observe else 0)
        tool_messages = [message for message in body["messages"] if message["role"] == "tool"]
        assert tool_messages == [
            {"role": "tool", "tool_call_id": "call_add", "content": "5"},
            {"role": "tool", "tool_call_id": "call_legacy", "content": "{'content': 'legacy', 'data': 'legacy-data'}"},
            {"role": "tool", "tool_call_id": "call_image", "content": "Created image."},
        ]
        assert image_url not in json.dumps(body)

    calls = [
        _tool_call("call_add", "add", '{"a": 2, "b": 3}'),
        _tool_call("call_legacy", "legacy_payload"),
        _tool_call("call_image", "create_image"),
    ]
    transport = _transport(calls, requests, before_reply)
    async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
        agent = AsyncAgent(model="gpt-4o", client=client, tools=[add, legacy_payload, create_image])
        if observe:
            result = await agent.run([{"role": "user", "content": "Create a sample image."}], stream=stream, on_tool_result=observe_result)
        else:
            result = await agent.run([{"role": "user", "content": "Create a sample image."}], stream=stream)
        if stream:
            chunks = [chunk async for chunk in cast(AsyncIterator[ChatCompletionChunk], result)]
            assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
            assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Done"
        else:
            assert isinstance(result, ChatCompletion)
            assert result.choices[0].message.content == "Done"

    assert len(requests) == 2
    if observe:
        assert [(event.tool_call_id, event.tool_name, event.status, event.content, event.data) for event in events] == [
            ("call_add", "add", "success", "5", None),
            ("call_legacy", "legacy_payload", "success", "{'content': 'legacy', 'data': 'legacy-data'}", None),
            ("call_image", "create_image", "success", "Created image.", {"image_url": image_url, "details": {"count": 1}}),
        ]
    assert image_url not in repr(ToolResult("Created image.", {"image_url": image_url}))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("mutate_event", [False, True])
async def test_observer_metadata_is_an_independent_snapshot(stream: bool, mutate_event: bool) -> None:
    events: list[ToolResultEvent] = []
    requests: list[dict[str, Any]] = []
    details: dict[str, JSONValue] = {"count": 0}
    images: list[JSONValue] = []
    data: dict[str, JSONValue] = {"details": details, "images": images}
    executions = 0

    @tool
    async def create_image() -> ToolResult:
        nonlocal executions
        executions += 1
        details["count"] = executions
        images.append(f"/images/generated-{executions}")
        return ToolResult("Created image.", data)

    async def observe_result(event: ToolResultEvent) -> None:
        events.append(event)
        if mutate_event and len(events) == 1:
            assert event.data is not None
            event_details = event.data["details"]
            event_images = event.data["images"]
            assert isinstance(event_details, dict)
            assert isinstance(event_images, list)
            event.data["observer"] = True
            event_details["count"] = -1
            event_images.append("/images/observer")

    def before_reply(body: dict[str, Any]) -> None:
        assert "/images/" not in json.dumps(body)

    calls = [_tool_call("call_1", "create_image"), _tool_call("call_2", "create_image")]
    transport = _transport(calls, requests, before_reply)
    async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
        agent = AsyncAgent(model="gpt-4o", client=client, tools=[create_image])
        result = await agent.run(
            [{"role": "user", "content": "Create two sample images."}],
            stream=stream,
            on_tool_result=observe_result,
        )
        if stream:
            async for _ in cast(AsyncIterator[ChatCompletionChunk], result):
                pass

    assert data == {"details": {"count": 2}, "images": ["/images/generated-1", "/images/generated-2"]}
    details["count"] = 3
    images.append("/images/generated-3")
    data["late"] = True

    first_data: dict[str, JSONValue] = {
        "details": {"count": -1 if mutate_event else 1},
        "images": ["/images/generated-1", "/images/observer"] if mutate_event else ["/images/generated-1"],
    }
    if mutate_event:
        first_data["observer"] = True
    assert events == [
        ToolResultEvent("call_1", "create_image", "success", "Created image.", first_data),
        ToolResultEvent(
            "call_2",
            "create_image",
            "success",
            "Created image.",
            {"details": {"count": 2}, "images": ["/images/generated-1", "/images/generated-2"]},
        ),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_content"),
    [
        ("exception", "Error: tool execution failed."),
        ("empty_content", "Error: invalid tool result."),
        ("non_string_content", "Error: invalid tool result."),
        ("malformed_args", "Error: invalid tool arguments."),
        ("nan_args", "Error: invalid tool arguments."),
        ("infinite_args", "Error: invalid tool arguments."),
        ("unknown_tool", "Error: unknown tool."),
    ],
)
async def test_tool_failures_emit_safe_error_events(failure: str, expected_content: str, caplog: pytest.LogCaptureFixture) -> None:
    events: list[ToolResultEvent] = []
    requests: list[dict[str, Any]] = []
    calls = [_tool_call("call_1", "missing_tool" if failure == "unknown_tool" else "create_image")]
    if failure == "malformed_args":
        calls[0]["function"]["arguments"] = '{"private": "synthetic-argument"'
    if failure == "nan_args":
        calls[0]["function"]["arguments"] = '{"value": NaN}'
    if failure == "infinite_args":
        calls[0]["function"]["arguments"] = '{"value": Infinity}'
    invalid_results = {
        "empty_content": ToolResult("", {"image_url": "/images/generated-1"}),
        "non_string_content": ToolResult(cast(Any, 1), {"image_url": "/images/generated-1"}),
    }

    @tool
    async def create_image(value: float | None = None) -> ToolResult:
        if failure == "exception":
            raise ValueError("synthetic-exception")
        return invalid_results.get(failure, ToolResult("Created image."))

    async def observe_result(event: ToolResultEvent) -> None:
        events.append(event)

    def before_reply(body: dict[str, Any]) -> None:
        assert len(events) == 1
        tool_message = next(message for message in body["messages"] if message["role"] == "tool")
        assert tool_message["content"] == expected_content == events[0].content

    transport = _transport(calls, requests, before_reply)
    with caplog.at_level(logging.INFO, logger="zipcoil.agent"):
        async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
            agent = AsyncAgent(model="gpt-4o", client=client, tools=[create_image])
            result = await agent.run([{"role": "user", "content": "Create a sample image."}], on_tool_result=observe_result)

    assert isinstance(result, ChatCompletion)
    assert len(requests) == 2
    assert events == [ToolResultEvent("call_1", calls[0]["function"]["name"], "error", expected_content)]
    for secret in ("synthetic-exception", "synthetic-argument", "synthetic-data", "/images/generated-1"):
        assert secret not in events[0].content
        assert secret not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('{"a": 2, "b": 3', id="incomplete-json"),
        pytest.param("not-json", id="invalid-json"),
        pytest.param('{"a": NaN, "b": 3}', id="nan"),
        pytest.param('{"a": Infinity, "b": 3}', id="infinity"),
        pytest.param('{"a": -Infinity, "b": 3}', id="negative-infinity"),
        pytest.param('{"a": 1e999, "b": 3}', id="positive-overflow"),
        pytest.param('{"a": -1e999, "b": 3}', id="negative-overflow"),
        pytest.param('{"a": {"values": [1e999]}, "b": 3}', id="nested-overflow"),
        pytest.param("[]", id="non-object"),
        pytest.param('{"a":' + "[" * 400 + "0" + "]" * 400 + ',"b":3}', id="deep-validation"),
        pytest.param('{"a":' + "[" * 2000 + "0" + "]" * 2000 + ',"b":3}', id="deep-json"),
    ],
)
async def test_argument_error_does_not_skip_later_tool_or_observer(arguments: str, stream: bool) -> None:
    events: list[ToolResultEvent] = []
    requests: list[dict[str, Any]] = []
    executions: list[tuple[int, int]] = []

    @tool
    async def add(a: int, b: int) -> int:
        executions.append((a, b))
        return a + b

    async def observe_result(event: ToolResultEvent) -> None:
        events.append(event)

    def before_reply(body: dict[str, Any]) -> None:
        assert events == [
            ToolResultEvent("call_bad", "add", "error", "Error: invalid tool arguments."),
            ToolResultEvent("call_good", "add", "success", "5"),
        ]
        assert [message for message in body["messages"] if message["role"] == "tool"] == [
            {"role": "tool", "tool_call_id": "call_bad", "content": events[0].content},
            {"role": "tool", "tool_call_id": "call_good", "content": events[1].content},
        ]

    calls = [_tool_call("call_bad", "add", arguments), _tool_call("call_good", "add", '{"a": 2, "b": 3}')]
    transport = _transport(calls, requests, before_reply)
    async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
        agent = AsyncAgent(model="gpt-4o", client=client, tools=[add])
        result = await agent.run([{"role": "user", "content": "Calculate a sum."}], stream=stream, on_tool_result=observe_result)
        if stream:
            chunks = [chunk async for chunk in cast(AsyncIterator[ChatCompletionChunk], result)]
            assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
            assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Done"
        else:
            assert isinstance(result, ChatCompletion)
            assert result.choices[0].message.content == "Done"

    assert executions == [(2, 3)]
    assert len(requests) == 2
    assert all(body["tools"] == [add.tool_schema] for body in requests)
    assert requests[0]["tools"][0]["function"]["strict"] is True


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param('{"a": 2, "b": 3', id="incomplete-json"),
        pytest.param("not-json", id="invalid-json"),
        pytest.param('{"a": NaN, "b": 3}', id="nan"),
        pytest.param('{"a": Infinity, "b": 3}', id="infinity"),
        pytest.param('{"a": -Infinity, "b": 3}', id="negative-infinity"),
        pytest.param('{"a": 1e999, "b": 3}', id="positive-overflow"),
        pytest.param('{"a": -1e999, "b": 3}', id="negative-overflow"),
        pytest.param('{"a": {"values": [1e999]}, "b": 3}', id="nested-overflow"),
        pytest.param("[]", id="non-object"),
        pytest.param('{"a":' + "[" * 400 + "0" + "]" * 400 + ',"b":3}', id="deep-validation"),
        pytest.param('{"a":' + "[" * 2000 + "0" + "]" * 2000 + ',"b":3}', id="deep-json"),
    ],
)
def test_sync_argument_error_does_not_skip_later_tool(arguments: str, stream: bool) -> None:
    requests: list[dict[str, Any]] = []
    executions: list[tuple[int, int]] = []

    @tool
    def add(a: int, b: int) -> int:
        executions.append((a, b))
        return a + b

    def before_reply(body: dict[str, Any]) -> None:
        assert [message for message in body["messages"] if message["role"] == "tool"] == [
            {"role": "tool", "tool_call_id": "call_bad", "content": "Error: invalid tool arguments."},
            {"role": "tool", "tool_call_id": "call_good", "content": "5"},
        ]

    calls = [_tool_call("call_bad", "add", arguments), _tool_call("call_good", "add", '{"a": 2, "b": 3}')]
    transport = _transport(calls, requests, before_reply)
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
        agent = Agent(model="gpt-4o", client=client, tools=[add])
        result = agent.run([{"role": "user", "content": "Calculate a sum."}], stream=stream)
        if stream:
            assert not isinstance(result, ChatCompletion)
            chunks = list(result)
            assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
            assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Done"
        else:
            assert isinstance(result, ChatCompletion)
            assert result.choices[0].message.content == "Done"

    assert executions == [(2, 3)]
    assert len(requests) == 2
    assert all(body["tools"] == [add.tool_schema] for body in requests)
    assert requests[0]["tools"][0]["function"]["strict"] is True


@pytest.mark.parametrize("stream", [False, True])
def test_tool_arguments_preserve_nested_json_values(stream: bool) -> None:
    requests: list[dict[str, Any]] = []
    executions: list[dict[str, Any]] = []
    payload = {"values": [1e308, -1.5, 2, "text", True, False, None], "nested": {"empty": []}}

    @tool(strict=False)
    def record_payload(payload: dict[str, Any]) -> str:
        executions.append(payload)
        return "Received JSON."

    def before_reply(body: dict[str, Any]) -> None:
        assert [message for message in body["messages"] if message["role"] == "tool"] == [
            {"role": "tool", "tool_call_id": "call_1", "content": "Received JSON."},
        ]

    calls = [_tool_call("call_1", "record_payload", json.dumps({"payload": payload}))]
    transport = _transport(calls, requests, before_reply)
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
        agent = Agent(model="gpt-4o", client=client, tools=[record_payload])
        result = agent.run([{"role": "user", "content": "Record a JSON payload."}], stream=stream)
        if stream:
            assert not isinstance(result, ChatCompletion)
            list(result)
        else:
            assert isinstance(result, ChatCompletion)
            assert result.choices[0].message.content == "Done"

    assert executions == [payload]
    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("observe", [False, True])
@pytest.mark.parametrize("metadata_kind", ["nested_bytes", "non_finite", "invalid_key", "non_object", "recursive"])
async def test_invalid_metadata_preserves_successful_result(
    metadata_kind: str, stream: bool, observe: bool, caplog: pytest.LogCaptureFixture
) -> None:
    events: list[ToolResultEvent] = []
    requests: list[dict[str, Any]] = []
    executions = 0
    recursive_data: dict[str, Any] = {}
    recursive_data["self"] = recursive_data
    invalid_data: dict[str, Any] = {
        "nested_bytes": {"image_url": "/images/generated-1", "nested": [b"synthetic-data"]},
        "non_finite": {"score": float("nan")},
        "invalid_key": {1: "synthetic-data"},
        "non_object": ["synthetic-data"],
        "recursive": recursive_data,
    }

    @tool
    async def create_image() -> ToolResult:
        nonlocal executions
        executions += 1
        return ToolResult("Created image.", invalid_data[metadata_kind])

    async def observe_result(event: ToolResultEvent) -> None:
        events.append(event)

    def before_reply(body: dict[str, Any]) -> None:
        tool_message = next(message for message in body["messages"] if message["role"] == "tool")
        assert tool_message == {"role": "tool", "tool_call_id": "call_1", "content": "Created image."}
        assert events == ([ToolResultEvent("call_1", "create_image", "success", "Created image.")] if observe else [])

    transport = _transport([_tool_call("call_1", "create_image")], requests, before_reply)
    with caplog.at_level(logging.WARNING, logger="zipcoil.agent"):
        async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
            agent = AsyncAgent(model="gpt-4o", client=client, tools=[create_image])
            result = await agent.run(
                [{"role": "user", "content": "Create a sample image."}],
                stream=stream,
                on_tool_result=observe_result if observe else None,
            )
            if stream:
                chunks = [chunk async for chunk in cast(AsyncIterator[ChatCompletionChunk], result)]
                assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
                assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Done"
            else:
                assert isinstance(result, ChatCompletion)
                assert result.choices[0].message.content == "Done"

    assert executions == 1
    assert len(requests) == 2
    assert len(caplog.records) == 1
    assert caplog.records[0].levelno == logging.WARNING
    assert "invalid metadata" in caplog.text
    assert "create_image" in caplog.text
    assert "call_1" in caplog.text
    for private_data in ("synthetic-data", "/images/generated-1"):
        assert private_data not in json.dumps(requests)
        assert private_data not in caplog.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("invalid_metadata", [False, True])
def test_sync_agent_sends_only_structured_content(stream: bool, invalid_metadata: bool) -> None:
    requests: list[dict[str, Any]] = []

    @tool
    def create_image() -> ToolResult:
        data: dict[str, Any] = {"image_url": "/images/generated-1"}
        if invalid_metadata:
            data["invalid"] = b"synthetic-data"
        return ToolResult("Created image.", data)

    def before_reply(body: dict[str, Any]) -> None:
        tool_message = next(message for message in body["messages"] if message["role"] == "tool")
        assert tool_message["content"] == "Created image."
        assert "/images/generated-1" not in json.dumps(body)

    transport = _transport([_tool_call("call_1", "create_image")], requests, before_reply)
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
        agent = Agent(model="gpt-4o", client=client, tools=[create_image])
        result = agent.run([{"role": "user", "content": "Create a sample image."}], stream=stream)
        if stream:
            assert not isinstance(result, ChatCompletion)
            chunks = list(result)
            assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
            assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Done"
        else:
            assert isinstance(result, ChatCompletion)
            assert result.choices[0].message.content == "Done"

    assert len(requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_observer_failure_stops_without_reexecuting_tool(stream: bool) -> None:
    requests: list[dict[str, Any]] = []
    executions = 0

    @tool
    async def create_image() -> ToolResult:
        nonlocal executions
        executions += 1
        return ToolResult("Created image.")

    async def observe_result(event: ToolResultEvent) -> None:
        raise RuntimeError("observer stopped")

    transport = _transport([_tool_call("call_1", "create_image")], requests)
    async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
        agent = AsyncAgent(model="gpt-4o", client=client, tools=[create_image])
        with pytest.raises(RuntimeError, match="observer stopped"):
            result = await agent.run([{"role": "user", "content": "Create a sample image."}], stream=stream, on_tool_result=observe_result)
            if stream:
                async for _ in cast(AsyncIterator[ChatCompletionChunk], result):
                    pass

    assert executions == 1
    assert len(requests) == 1


@pytest.mark.asyncio
async def test_cancellation_does_not_emit_result() -> None:
    events: list[ToolResultEvent] = []
    requests: list[dict[str, Any]] = []

    @tool
    async def create_image() -> ToolResult:
        raise asyncio.CancelledError

    async def observe_result(event: ToolResultEvent) -> None:
        events.append(event)

    transport = _transport([_tool_call("call_1", "create_image")], requests)
    async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
        agent = AsyncAgent(model="gpt-4o", client=client, tools=[create_image])
        with pytest.raises(asyncio.CancelledError):
            await agent.run([{"role": "user", "content": "Create a sample image."}], on_tool_result=observe_result)

    assert events == []
    assert len(requests) == 1
