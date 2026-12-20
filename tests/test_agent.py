import json
from typing import Any, assert_type

import httpx
import pytest
from openai import OpenAI
from openai.types.chat import ChatCompletion

from zipcoil import Agent, AgentCompletion, tool


def test_agent_rejects_async_tools() -> None:
    @tool
    def sync_tool(x: int) -> int:
        return x

    @tool
    async def async_tool(x: int) -> int:
        return x

    with OpenAI(api_key="test-key") as client:
        with pytest.raises(ValueError, match=r"async_tool.*?an async function"):
            Agent(model="gpt-4", client=client, tools=[sync_tool, async_tool])


def test_agent_non_stream_still_returns_chat_completion() -> None:
    @tool
    def add(a: int, b: int) -> int:
        return a + b

    requests: list[dict[str, Any]] = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        tool_turn = len(requests) == 1
        message: dict[str, Any] = {"role": "assistant", "content": None if tool_turn else "Done"}
        if tool_turn:
            message["tool_calls"] = [
                {"id": "call_1", "type": "function", "function": {"name": "add", "arguments": '{"a": 1, "b": 2}'}}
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

    with OpenAI(api_key="test-key", http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
        result = assert_type(
            Agent("gpt-4", client, [add]).run([{"role": "user", "content": "Please add 1 and 2"}]), AgentCompletion
        )

    assert isinstance(result, ChatCompletion)
    assert result.choices[0].finish_reason == "stop"
    assert result.choices[0].message.content == "Done"
    assert requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "call_1", "content": "3"}
