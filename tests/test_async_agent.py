import asyncio
import json
from typing import Any, assert_type

import httpx
import pytest
from openai import AsyncOpenAI

from zipcoil import AgentCompletion, AsyncAgent, ToolResultEvent, tool
from zipcoil.types import AsyncToolProtocol, ToolProtocol


@pytest.mark.asyncio
@pytest.mark.parametrize("scenario", ["async", "mixed", "error"])
async def test_async_agent_tools(scenario: str) -> None:
    @tool
    async def add_async(a: int, b: int) -> int:
        await asyncio.sleep(0)
        return a + b

    @tool
    async def multiply_async(x: int, y: int) -> int:
        await asyncio.sleep(0)
        return x * y

    @tool
    def subtract_sync(a: int, b: int) -> int:
        return a - b

    @tool
    def divide_with_error(a: int, b: int) -> float:
        if b == 0:
            raise ValueError("Cannot divide by zero")
        return a / b

    tools: list[ToolProtocol | AsyncToolProtocol]
    if scenario == "async":
        tools = [add_async, multiply_async]
        calls = [("add_async", '{"a": 5, "b": 3}'), ("multiply_async", '{"x": 4, "y": 2}')]
        expected = ["8", "8"]
    elif scenario == "mixed":
        tools = [add_async, subtract_sync]
        calls = [("add_async", '{"a": 10, "b": 5}'), ("subtract_sync", '{"a": 20, "b": 8}')]
        expected = ["15", "12"]
    else:
        tools = [divide_with_error]
        calls = [("divide_with_error", '{"a": 10, "b": 0}')]
        expected = ["Error: tool execution failed."]

    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        tool_turn = len(requests) == 1
        message: dict[str, Any] = {"role": "assistant", "content": None if tool_turn else "Done"}
        if tool_turn:
            message["tool_calls"] = [
                {"id": f"call_{index}", "type": "function", "function": {"name": name, "arguments": arguments}}
                for index, (name, arguments) in enumerate(calls)
            ]
        return httpx.Response(
            200,
            json={
                "id": "completion_1",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-4",
                "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_turn else "stop"}],
            },
        )

    async with AsyncOpenAI(
        api_key="test-key", http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
    ) as client:
        result = assert_type(
            await AsyncAgent("gpt-4", client, tools).run([{"role": "user", "content": "Do some math"}]), AgentCompletion
        )

    assert result.choices[0].finish_reason == "stop"
    assert result.choices[0].message.content == "Done"
    assert len(requests) == 2
    assert [message["content"] for message in requests[1]["messages"] if message["role"] == "tool"] == expected
    assert result.tool_results == [
        ToolResultEvent(f"call_{index}", name, "error" if scenario == "error" else "success", content)
        for index, ((name, _), content) in enumerate(zip(calls, expected))
    ]


@pytest.mark.asyncio
async def test_async_agent_duplicate_tool_names() -> None:
    @tool
    def duplicate_name(x: int) -> int:
        return x

    @tool
    def duplicate_name_2(y: int) -> int:
        return y * 2

    duplicate_name_2.tool_schema["function"]["name"] = "duplicate_name"
    async with AsyncOpenAI(api_key="test-key") as client:
        with pytest.raises(ValueError, match=r"Duplicate.*tool name"):
            AsyncAgent(model="gpt-4", client=client, tools=[duplicate_name, duplicate_name_2])


@pytest.mark.asyncio
async def test_async_agent_undecorated_tool() -> None:
    def undecorated_tool(x: int) -> int:
        return x

    async with AsyncOpenAI(api_key="test-key") as client:
        with pytest.raises(ValueError, match=r"not decorated.*@tool"):
            AsyncAgent(model="gpt-4", client=client, tools=[undecorated_tool])  # ty: ignore[invalid-argument-type]
