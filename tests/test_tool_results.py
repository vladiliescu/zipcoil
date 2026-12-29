import asyncio
import json
import logging
import runpy
import sys
from collections.abc import AsyncIterator, Callable, Coroutine
from enum import Enum
from functools import partial
from io import StringIO
from typing import Any, Dict, List, Literal, Optional, cast

import httpx
import pytest
from examples.apps.todo_chatbot import app as todo_chatbot
from examples.comparisons import basic_openai, basic_zipcoil, tasks_openai, tasks_zipcoil
from openai import AsyncOpenAI, OpenAI
from openai.types.chat import ChatCompletion, ChatCompletionChunk
from pydantic import TypeAdapter

from zipcoil import Agent, AgentCompletion, AgentStream, AsyncAgent, AsyncAgentStream, ToolResult, ToolResultEvent, tool
from zipcoil.types import JSONValue


class _Color(Enum):
    RED = "red"
    BLUE = "blue"


class _Priority(Enum):
    LOW = 1
    HIGH = 2


class _Enabled(Enum):
    YES = True
    NO = False


class _Score(Enum):
    LOW = 1.0
    HIGH = 2.5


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
    *,
    turns: list[list[dict[str, Any]]] | None = None,
) -> httpx.MockTransport:
    tool_turns = [calls] if turns is None else turns

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        turn_index = len(requests) - 1
        turn_calls = tool_turns[turn_index] if turn_index < len(tool_turns) else []
        if turn_index > 0 and before_reply is not None:
            before_reply(body)
        return _response(turn_calls, body.get("stream", False), bool(turn_calls))

    return httpx.MockTransport(respond)


@pytest.mark.parametrize("run", [basic_openai.run, basic_zipcoil.run], ids=["openai", "zipcoil"])
def test_basic_examples_send_both_results_back_to_the_model(
    run: Callable[[OpenAI], None], capsys: pytest.CaptureFixture[str]
) -> None:
    requests: list[dict[str, Any]] = []
    calls = [
        _tool_call("weather", "get_weather", '{"city":"Paris"}'),
        _tool_call("product", "multiply", '{"a":15,"b":23}'),
    ]
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=_transport(calls, requests))) as client:
        run(client)

    assert requests[1]["messages"][-2:] == [
        {"role": "tool", "tool_call_id": "weather", "content": "It's 20 degrees Celsius in Paris."},
        {"role": "tool", "tool_call_id": "product", "content": "345"},
    ]
    assert capsys.readouterr().out.strip() == "Done"


@pytest.mark.parametrize("run", [tasks_openai.run, tasks_zipcoil.run], ids=["openai", "zipcoil"])
def test_task_examples_keep_new_task_ids_out_of_the_conversation(
    run: Callable[[OpenAI], None], capsys: pytest.CaptureFixture[str]
) -> None:
    requests: list[dict[str, Any]] = []
    calls = [
        _tool_call("duplicate", "create_task", '{"title":"Update changelog"}'),
        _tool_call("invalid", "create_task", '{"title":42}'),
        _tool_call("new", "create_task", '{"title":"Draft release notes"}'),
    ]
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=_transport(calls, requests))) as client:
        run(client)

    assert all(request["stream"] for request in requests)
    results = [m for m in requests[1]["messages"] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in results] == ["duplicate", "invalid", "new"]
    assert results[0]["content"] == "Error: tool execution failed."
    assert results[1]["content"].startswith("Error:")
    assert results[2]["content"] == "Created task 'Draft release notes'."

    reply, link = capsys.readouterr().out.splitlines()
    assert reply == "Done"
    assert link.startswith("Draft release notes: /tasks/")
    task_id = link.split("/")[-1]
    assert task_id and task_id not in json.dumps(requests)


def test_todo_chatbot_keeps_the_conversation_and_tasks_across_turns(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "todo-deployment")
    monkeypatch.setattr(sys, "stdin", StringIO("Add buy milk.\nMark it done.\nWhat's on my list?\nquit\n"))
    requests: list[dict[str, Any]] = []
    turns = [
        [_tool_call("add", "add_task", '{"title":"Buy milk"}')],
        [],
        [_tool_call("complete", "complete_task", '{"task_id":1}')],
        [],
        [_tool_call("list", "list_tasks")],
    ]
    transport = _transport([], requests, turns=turns)
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
        todo_chatbot.run(client)

    assert requests[2]["messages"][-3:] == [
        {"role": "user", "content": "Add buy milk."},
        {"role": "assistant", "content": "Done"},
        {"role": "user", "content": "Mark it done."},
    ]
    assert requests[-1]["messages"][-1]["content"] == "1. [x] Buy milk"
    assert capsys.readouterr().out.count("Assistant: Done") == 3


def test_todo_chatbot_rejects_unknown_tasks_and_starts_each_chat_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "todo-deployment")
    with OpenAI(api_key="test-key") as client:
        tools = todo_chatbot.create_agent(client).tool_map
        tools["add_task"](title="Buy milk")
        assert tools["complete_task"](task_id=0) == "Task 0 was not found."
        assert tools["list_tasks"]() == "1. [ ] Buy milk"
        assert todo_chatbot.create_agent(client).tool_map["list_tasks"]() == "Your to-do list is empty."


def test_todo_chatbot_uses_azure_v1_without_an_api_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_VERSION", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_VERSION", raising=False)
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://todo.openai.azure.com/openai/v1/")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "todo-deployment")
    monkeypatch.setattr(sys, "stdin", StringIO("quit\n"))

    namespace = runpy.run_path(todo_chatbot.__file__, run_name="__main__")
    client = namespace["client"]
    assert str(client.base_url) == "https://todo.openai.azure.com/openai/v1/"
    assert "api-version" not in client.default_query
    assert todo_chatbot.create_agent(client).model == "todo-deployment"


@pytest.mark.parametrize(
    ("annotation", "value", "error"),
    [
        (int, "42", "an integer"),
        (int, True, "an integer"),
        (int, 42.0, "an integer"),
        (float, 42, None),
        (float, True, "a number"),
        (str, 42, "a string"),
        (bool, 1, "a boolean"),
        (type(None), False, "expected null"),
        (list[int], [1, True], "[1]; expected an integer"),
        (list[int], {}, "a list"),
        (dict[str, int], [], "an object"),
        (dict[str, list[int]], {"private-user-key": ["private-value"]}, "[*][0]; expected an integer"),
        (Dict[str, List[Optional[int]]], {"items": [None, 42]}, None),
        (int | str, "42", None),
        (int | str, False, "matching its schema"),
        (int | None, "42", "an integer"),
        (Any, {"items": [None, True, 1, "anything"]}, None),
        (list, [1, "anything", None, {"items": True}], None),
        (dict, {"anything": [None, 1]}, None),
        (Literal["small", "large"], "small", None),
        (Literal["small", "large"], "private-value", "an allowed value"),
        (_Color, "red", None),
        (_Color, "private-value", "an allowed value"),
        (_Priority, 1, None),
        (_Priority, True, "an integer"),
        (_Priority, 3, "an allowed value"),
        (_Enabled, True, None),
        (_Enabled, 1, "a boolean"),
        (_Score, 1, None),
        (_Score, True, "a number"),
        (list[dict[str, _Priority | None]], [{"priority": 1}, {"priority": None}], None),
        (list[dict[str, _Priority | None]], [{"private-user-key": True}], "[0][*]; expected an integer"),
    ],
)
def test_argument_validation_checks_types_without_converting_arguments(
    annotation: Any, value: Any, error: str | None
) -> None:
    seen: list[Any] = []

    @tool(strict=False, validate=True)
    def echo(value: annotation) -> Any:
        seen.append(value)
        return "ok"

    with OpenAI(api_key="test-key") as client:
        result = Agent("gpt-4o", client, [echo])._call_tool("call_1", "echo", {"value": value})

    if error is None:
        assert result.status == "success"
        assert seen[0] is value
    else:
        assert result.status == "error"
        assert "parameter 'value'" in result.content
        assert error in result.content
        assert seen == []
        assert "private-user-key" not in result.content
        assert "private-value" not in result.content


def test_other_invalid_parameters_do_not_hide_the_first_invalid_list_item() -> None:
    @tool(validate=True)
    def update(prices: list[int], quantity: int) -> str:
        return "Updated"

    with OpenAI(api_key="test-key") as client:
        agent = Agent("gpt-4o", client, [update])
        result = agent._call_tool("call_1", "update", {"prices": ["wrong"], "quantity": "wrong"})

    assert result.status == "error"
    assert result.content == "Error: invalid tool arguments for parameter 'prices'[0]; expected an integer."


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("no_tool_results", [False, True])
async def test_validation_errors_preserve_events_and_allow_model_corrections(
    asynchronous: bool, stream: bool, no_tool_results: bool, caplog: pytest.LogCaptureFixture
) -> None:
    requests: list[dict[str, Any]] = []
    events: list[ToolResultEvent] = []
    executions: list[tuple[int, int]] = []

    @tool(validate=True)
    def add(a: int, b: int = 3) -> ToolResult:
        executions.append((a, b))
        if a == -1:
            TypeAdapter(int).validate_python("private-exception")
        return ToolResult(str(a + b), {"sum": a + b})

    @tool(validate=True)
    async def async_add(a: int, b: int = 3) -> ToolResult:
        return add(a=a, b=b)

    name = "async_add" if asynchronous else "add"
    turns = [
        [
            _tool_call("bad", name, '{"a": "private-value"}'),
            _tool_call("missing", name),
            _tool_call("extra", name, '{"a": 1, "private-user-key": "private-value"}'),
            _tool_call("ok", name, '{"a": 2}'),
            _tool_call("failure", name, '{"a": -1}'),
        ],
        [_tool_call("corrected", name, '{"a": 42}')],
    ]
    transport = _transport([], requests, turns=turns)
    with caplog.at_level(logging.INFO, logger="zipcoil.agent"):
        if asynchronous:
            async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
                agent = AsyncAgent("gpt-4o", client, [async_add])
                result = await agent.run([], stream=stream, on_tool_result=events.append, no_tool_results=no_tool_results)
                if isinstance(result, AsyncAgentStream):
                    assert [chunk async for chunk in result]
        else:
            with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
                agent = Agent("gpt-4o", client, [add])
                result = agent.run([], stream=stream, on_tool_result=events.append, no_tool_results=no_tool_results)
                if isinstance(result, AgentStream):
                    assert list(result)

    assert executions == [(2, 3), (-1, 3), (42, 3)]
    assert events == [
        ToolResultEvent("bad", name, "error", "Error: invalid tool arguments for parameter 'a'; expected an integer."),
        ToolResultEvent("missing", name, "error", "Error: invalid tool arguments; required parameter 'a' is missing."),
        ToolResultEvent(
            "extra", name, "error", "Error: invalid tool arguments; unexpected parameter. Use only declared parameters."
        ),
        ToolResultEvent("ok", name, "success", "5", {"sum": 5}),
        ToolResultEvent("failure", name, "error", "Error: tool execution failed."),
        ToolResultEvent("corrected", name, "success", "45", {"sum": 45}),
    ]
    assert [m["content"] for m in requests[1]["messages"] if m["role"] == "tool"] == [e.content for e in events[:-1]]
    assert result.tool_results == ([] if no_tool_results else events)
    for secret in ("private-value", "private-user-key", "private-exception"):
        assert secret not in caplog.text


def test_validation_handles_python_defaults_and_pydantic_reserved_names() -> None:
    default_values: list[int] = [1, 2]
    seen: list[object] = []

    @tool(validate=True)
    def echo(_value: int, *, model_dump: list[int] = default_values, model_config: str = "ok") -> bytes:
        seen.extend([_value, model_dump, model_config])
        return b"outputs are not validated"

    with OpenAI(api_key="test-key") as client:
        agent = Agent("gpt-4o", client, [echo])
        assert agent._call_tool("call_1", "echo", {"_value": 42}).status == "success"
        assert agent._call_tool("call_2", "echo", {"_value": "42"}).status == "error"
        assert agent._call_tool("call_3", "echo", {"_value": 42, "model_dump": None}).status == "error"
    assert seen == [42, [1, 2], "ok"]
    assert seen[1] is default_values


def test_validation_is_opt_in_and_does_not_require_new_protocol_attributes() -> None:
    @tool(validate=True)
    def echo(value: int) -> Any:
        return value

    unvalidated = tool(echo, validate=False)

    class ExternalTool:
        tool_schema = echo.tool_schema

        def __call__(self, **kwargs: Any) -> Any:
            return kwargs["value"]

    with OpenAI(api_key="test-key") as client:
        for user_tool in (unvalidated, ExternalTool()):
            agent = Agent("gpt-4o", client, [user_tool])
            assert agent._call_tool("call_1", "echo", {"value": "unchanged"}).content == "unchanged"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("observe", [False, True])
@pytest.mark.parametrize("no_tool_results", [False, True])
async def test_async_tool_results_keep_metadata_out_of_model_messages(
    stream: bool, observe: bool, no_tool_results: bool
) -> None:
    events: list[ToolResultEvent] = []
    requests: list[dict[str, Any]] = []
    image_url = "/images/generated-1"

    @tool
    def add(a: int, b: int) -> int:
        return a + b

    @tool
    def legacy_payload() -> dict[str, str]:
        assert len(events) == (1 if observe else 0)
        return {"content": "legacy", "data": "legacy-data"}

    @tool
    async def create_image() -> ToolResult:
        assert len(events) == (2 if observe else 0)
        return ToolResult("Created image.", {"image_url": image_url, "details": {"count": 1}})

    async def observe_result(event: ToolResultEvent) -> None:
        await asyncio.sleep(0)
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
        result = await agent.run(
            [{"role": "user", "content": "Create a sample image."}],
            stream=stream,
            on_tool_result=observe_result if observe else None,
            no_tool_results=no_tool_results,
        )
        if stream:
            assert isinstance(result, AsyncAgentStream)
            assert result.tool_results == []
            chunks = [chunk async for chunk in cast(AsyncIterator[ChatCompletionChunk], result)]
            assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
            assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks) == "Done"
        else:
            assert isinstance(result, AgentCompletion)
            assert result.choices[0].message.content == "Done"

    assert len(requests) == 2
    assert all("on_tool_result" not in body and "no_tool_results" not in body for body in requests)
    expected = [
        ToolResultEvent("call_add", "add", "success", "5"),
        ToolResultEvent("call_legacy", "legacy_payload", "success", "{'content': 'legacy', 'data': 'legacy-data'}"),
        ToolResultEvent(
            "call_image", "create_image", "success", "Created image.", {"image_url": image_url, "details": {"count": 1}}
        ),
    ]
    assert result.tool_results == ([] if no_tool_results else expected)
    if observe:
        assert [(event.tool_call_id, event.tool_name, event.status, event.content, event.data) for event in events] == [
            ("call_add", "add", "success", "5", None),
            ("call_legacy", "legacy_payload", "success", "{'content': 'legacy', 'data': 'legacy-data'}", None),
            (
                "call_image",
                "create_image",
                "success",
                "Created image.",
                {"image_url": image_url, "details": {"count": 1}},
            ),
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
    assert result.tool_results == [
        ToolResultEvent(
            "call_1",
            "create_image",
            "success",
            "Created image.",
            {"details": {"count": 1}, "images": ["/images/generated-1"]},
        ),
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
async def test_tool_failures_emit_safe_error_events(
    failure: str, expected_content: str, caplog: pytest.LogCaptureFixture
) -> None:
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
            result = await agent.run(
                [{"role": "user", "content": "Create a sample image."}], on_tool_result=observe_result
            )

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
        pytest.param('{"a":' + "[" * 400 + "NaN" + "]" * 400 + ',"b":3}', id="deep-validation"),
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
        result = await agent.run(
            [{"role": "user", "content": "Calculate a sum."}], stream=stream, on_tool_result=observe_result
        )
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
        pytest.param('{"a":' + "[" * 400 + "NaN" + "]" * 400 + ',"b":3}', id="deep-validation"),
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

    transport = _transport([_tool_call("call_1", "create_image"), _tool_call("call_2", "create_image")], requests)
    async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
        agent = AsyncAgent(model="gpt-4o", client=client, tools=[create_image])
        with pytest.raises(RuntimeError, match="observer stopped"):
            result = await agent.run(
                [{"role": "user", "content": "Create a sample image."}], stream=stream, on_tool_result=observe_result
            )
            if stream:
                async for _ in cast(AsyncIterator[ChatCompletionChunk], result):
                    pass

    assert executions == 1
    assert len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_cancellation_does_not_emit_result(stream: bool) -> None:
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
            result = await agent.run(
                [{"role": "user", "content": "Create a sample image."}], stream=stream, on_tool_result=observe_result
            )
            if isinstance(result, AsyncAgentStream):
                async for _ in result:
                    pass
        if stream:
            assert result.tool_results == []

    assert events == []
    assert len(requests) == 1


@pytest.mark.parametrize("stream", [False, True])
def test_sync_callback_failure_stops_without_reexecuting_tool(stream: bool) -> None:
    requests: list[dict[str, Any]] = []
    executions = 0

    @tool
    def create_image() -> ToolResult:
        nonlocal executions
        executions += 1
        return ToolResult("Created image.")

    def observe_result(event: ToolResultEvent) -> None:
        raise RuntimeError("observer stopped")

    transport = _transport([_tool_call("call_1", "create_image"), _tool_call("call_2", "create_image")], requests)
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
        agent = Agent("gpt-4o", client, [create_image])
        with pytest.raises(RuntimeError, match="observer stopped"):
            result = agent.run([], stream=stream, on_tool_result=observe_result)
            if isinstance(result, AgentStream):
                list(result)
        if stream:
            assert result.tool_results == [ToolResultEvent("call_1", "create_image", "success", "Created image.")]

    assert executions == 1 and len(requests) == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("no_tool_results", [False, True])
@pytest.mark.parametrize("callback_kind", ["function", "partial", "callable", "partial_callable"])
def test_sync_agent_rejects_async_callback_before_execution(
    stream: bool, no_tool_results: bool, callback_kind: str
) -> None:
    requests: list[dict[str, Any]] = []
    executions: list[str] = []

    @tool
    def create_image() -> ToolResult:
        executions.append("tool")
        return ToolResult("Created image.")

    async def observe_result(event: ToolResultEvent) -> None:
        executions.append("callback")

    class Observer:
        async def __call__(self, event: ToolResultEvent, *, prefix: str = "progress") -> None:
            await observe_result(event)

    callbacks = {
        "function": observe_result,
        "partial": partial(observe_result),
        "callable": Observer(),
        "partial_callable": partial(Observer(), prefix="progress"),
    }
    transport = _transport([_tool_call("call_1", "create_image")], requests)
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
        agent = Agent("gpt-4o", client, [create_image])
        with pytest.raises(ValueError, match=r"async.*AsyncAgent"):
            agent.run(  # ty: ignore[no-matching-overload]
                [],
                stream=stream,
                no_tool_results=no_tool_results,
                on_tool_result=callbacks[callback_kind],
            )

    assert requests == [] and executions == []


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("no_tool_results", [False, True])
def test_sync_agent_rejects_awaitable_callback_results(stream: bool, no_tool_results: bool) -> None:
    requests: list[dict[str, Any]] = []
    executions: list[str] = []
    notifications: list[Coroutine[Any, Any, None]] = []

    @tool
    def create_image() -> ToolResult:
        executions.append("tool")
        return ToolResult("Created image.")

    async def callback(event: ToolResultEvent) -> None:
        executions.append("callback")

    def observe_result(event: ToolResultEvent) -> Coroutine[Any, Any, None]:
        notification = callback(event)
        notifications.append(notification)
        return notification

    transport = _transport([_tool_call("call_1", "create_image"), _tool_call("call_2", "create_image")], requests)
    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
        agent = Agent("gpt-4o", client, [create_image])
        with pytest.raises(ValueError, match=r"awaitable.*AsyncAgent"):
            result = agent.run(  # ty: ignore[no-matching-overload]
                [], stream=stream, no_tool_results=no_tool_results, on_tool_result=observe_result
            )
            if isinstance(result, AgentStream):
                list(result)
        if stream:
            assert result.tool_results == (
                [] if no_tool_results else [ToolResultEvent("call_1", "create_image", "success", "Created image.")]
            )

    assert len(requests) == 1 and executions == ["tool"]
    assert len(notifications) == 1 and getattr(notifications[0], "cr_frame") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous_callback", [False, True])
async def test_callback_cancellation_keeps_completed_result(asynchronous_callback: bool) -> None:
    requests: list[dict[str, Any]] = []
    executions = 0

    @tool
    async def create_image() -> ToolResult:
        nonlocal executions
        executions += 1
        return ToolResult("Created image.")

    def cancel(event: ToolResultEvent) -> None:
        raise asyncio.CancelledError

    async def cancel_async(event: ToolResultEvent) -> None:
        await asyncio.sleep(0)
        raise asyncio.CancelledError

    transport = _transport([_tool_call("call_1", "create_image"), _tool_call("call_2", "create_image")], requests)
    async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
        stream = await AsyncAgent("gpt-4o", client, [create_image]).run(
            [], stream=True, on_tool_result=cancel_async if asynchronous_callback else cancel
        )
        with pytest.raises(asyncio.CancelledError):
            async for _ in stream:
                pass

    assert stream.tool_results == [ToolResultEvent("call_1", "create_image", "success", "Created image.")]
    assert executions == 1 and len(requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("observe", [False, True])
@pytest.mark.parametrize("no_tool_results", [False, True])
async def test_tool_results_across_turns(
    asynchronous: bool, stream: bool, observe: bool, no_tool_results: bool
) -> None:
    events: list[ToolResultEvent] = []
    requests: list[dict[str, Any]] = []
    data: dict[str, JSONValue] = {"details": {"count": 0}, "images": []}
    executions = 0

    @tool
    def create_image() -> ToolResult:
        nonlocal executions
        assert len(events) == (executions if observe else 0)
        executions += 1
        details = data["details"]
        images = data["images"]
        assert isinstance(details, dict) and isinstance(images, list)
        details["count"] = executions
        images.append(f"/images/{executions}")
        return ToolResult("Created image.", data)

    @tool
    def fail() -> str:
        raise ValueError("private failure")

    expected = [
        ToolResultEvent(
            "call_1", "create_image", "success", "Created image.", {"details": {"count": 1}, "images": ["/images/1"]}
        ),
        ToolResultEvent(
            "call_2",
            "create_image",
            "success",
            "Created image.",
            {"details": {"count": 2}, "images": ["/images/1", "/images/2"]},
        ),
        ToolResultEvent("call_fail", "fail", "error", "Error: tool execution failed."),
        ToolResultEvent("call_unknown", "unknown", "error", "Error: unknown tool."),
        ToolResultEvent("call_bad", "create_image", "error", "Error: invalid tool arguments."),
    ]

    def observe_result(event: ToolResultEvent) -> None:
        events.append(event)
        if event.data is not None:
            event.data["callback"] = True
            details = event.data["details"]
            images = event.data["images"]
            assert isinstance(details, dict) and isinstance(images, list)
            details["count"] = -1
            images.append("/images/callback")

    def before_reply(body: dict[str, Any]) -> None:
        count = 1 if len(requests) == 2 else len(expected)
        assert len(events) == (count if observe else 0)
        assert [message["content"] for message in body["messages"] if message["role"] == "tool"] == [
            event.content for event in expected[:count]
        ]
        assert "/images/" not in json.dumps(body)
        assert "on_tool_result" not in body and "no_tool_results" not in body

    turns = [
        [_tool_call("call_1", "create_image")],
        [
            _tool_call("call_2", "create_image"),
            _tool_call("call_fail", "fail"),
            _tool_call("call_unknown", "unknown"),
            _tool_call("call_bad", "create_image", "not-json"),
        ],
    ]
    transport = _transport([], requests, before_reply, turns=turns)
    if asynchronous:
        async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
            result = await AsyncAgent("gpt-4o", client, [create_image, fail]).run(
                [{"role": "user", "content": "Create images."}],
                stream=stream,
                on_tool_result=observe_result if observe else None,
                no_tool_results=no_tool_results,
            )
            if isinstance(result, AsyncAgentStream):
                assert result.tool_results == []
                assert all(isinstance(chunk, ChatCompletionChunk) for chunk in [chunk async for chunk in result])
    else:
        with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
            result = Agent("gpt-4o", client, [create_image, fail]).run(
                [{"role": "user", "content": "Create images."}],
                stream=stream,
                on_tool_result=observe_result if observe else None,
                no_tool_results=no_tool_results,
            )
            if isinstance(result, AgentStream):
                assert result.tool_results == []
                assert all(isinstance(chunk, ChatCompletionChunk) for chunk in result)

    assert len(requests) == 3 and executions == 2
    assert result.tool_results == ([] if no_tool_results else expected)
    assert all(event.data is not data for event in result.tool_results)
    assert data == {"details": {"count": 2}, "images": ["/images/1", "/images/2"]}
    assert [event.tool_call_id for event in events] == ([event.tool_call_id for event in expected] if observe else [])
    data["late"] = True
    assert result.tool_results == ([] if no_tool_results else expected)
    if isinstance(result, AgentCompletion):
        assert "/images/" not in result.model_dump_json()
        assert "_tool_results" not in vars(result)
        assert "/images/" not in json.dumps(result, default=vars)
        assert "tool_results" not in result.model_dump()
        assert "/images/" not in repr(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("sparse", [False, True])
async def test_completion_preserves_sdk_fields_and_request_id(asynchronous: bool, sparse: bool) -> None:
    payload = {
        "id": "completion_1",
        "object": "chat.completion",
        "created": 123,
        "model": "gpt-4o",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "Done", "extra_message": True},
                "finish_reason": "stop",
                "logprobs": None,
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        "service_tier": "default",
        "system_fingerprint": "fingerprint",
        "extra_field": {"value": [1, 2]},
    }
    if sparse:
        for name in ("usage", "service_tier", "system_fingerprint"):
            payload.pop(name)

    def respond(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload, headers={"x-request-id": "request_1"})

    transport = httpx.MockTransport(respond)
    if asynchronous:
        async with AsyncOpenAI(api_key="test-key", http_client=httpx.AsyncClient(transport=transport)) as client:
            original = await client.chat.completions.create(model="gpt-4o", messages=[])
            agent = AsyncAgent("gpt-4o", client, [])
            first = await agent.run([])
            second = await agent.run([], no_tool_results=True)
    else:
        with OpenAI(api_key="test-key", http_client=httpx.Client(transport=transport)) as client:
            original = client.chat.completions.create(model="gpt-4o", messages=[])
            agent = Agent("gpt-4o", client, [])
            first = agent.run([])
            second = agent.run([], no_tool_results=True)

    assert isinstance(first, AgentCompletion) and isinstance(first, ChatCompletion)
    assert first.model_dump() == original.model_dump()
    assert first.model_dump_json() == original.model_dump_json()
    assert first.model_dump(exclude_unset=True) == original.model_dump(exclude_unset=True)
    assert first.to_dict() == original.to_dict()
    assert first.to_json() == original.to_json()
    assert first._request_id == original._request_id == "request_1"
    assert first.tool_results == second.tool_results == []
    assert first.tool_results is not second.tool_results
    assert "tool_results" not in repr(first)
    converted = AgentCompletion.from_completion(
        original,
        [ToolResultEvent("call_image", "create_image", "success", "Created image.", {"image_url": "/images/private"})],
    )
    assert converted.choices[0] is original.choices[0]
    assert converted.choices[0].message is original.choices[0].message
    assert converted.usage is original.usage
    assert getattr(converted, "extra_field") is getattr(original, "extra_field")
    assert "_tool_results" not in vars(converted)
    assert "/images/private" not in json.dumps(converted, default=vars)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_concurrent_runs_keep_separate_results(stream: bool) -> None:
    @tool
    async def echo(value: str) -> ToolResult:
        await asyncio.sleep(0)
        return ToolResult("Echoed.", {"value": value})

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        value = body["messages"][0]["content"]
        calls = [_tool_call(f"call_{value}", "echo", json.dumps({"value": value}))]
        return _response(calls, stream, body["messages"][-1]["role"] == "user")

    async with AsyncOpenAI(
        api_key="test-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
    ) as client:
        agent = AsyncAgent("gpt-4o", client, [echo])

        async def run(value: str) -> AgentCompletion | AsyncAgentStream:
            result = await agent.run([{"role": "user", "content": value}], stream=stream)
            if isinstance(result, AsyncAgentStream):
                async for _ in result:
                    pass
            return result

        first, second = await asyncio.gather(run("first"), run("second"))

    assert first.tool_results == [ToolResultEvent("call_first", "echo", "success", "Echoed.", {"value": "first"})]
    assert second.tool_results == [ToolResultEvent("call_second", "echo", "success", "Echoed.", {"value": "second"})]
    assert first.tool_results is not second.tool_results
