"""Weather and arithmetic with the OpenAI SDK. Compare with basic_zipcoil.py."""

import json
import os
from typing import cast

from openai import OpenAI, pydantic_function_tool
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

PROMPT = "Use both tools to tell me the weather in Paris and calculate 15 * 23."


def get_weather(city: str) -> str:
    """Get a sample temperature for a city."""
    return f"It's 20 degrees Celsius in {city}."


def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


class WeatherArgs(BaseModel):
    city: str


class MultiplyArgs(BaseModel):
    a: int
    b: int


def run(client: OpenAI) -> None:
    model = os.getenv("OPENAI_MODEL", "gpt-4o")
    tools = [
        pydantic_function_tool(WeatherArgs, name="get_weather", description=get_weather.__doc__),
        pydantic_function_tool(MultiplyArgs, name="multiply", description=multiply.__doc__),
    ]
    functions = {"get_weather": get_weather, "multiply": multiply}
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": PROMPT}]

    for _ in range(10):
        result = client.chat.completions.create(model=model, messages=messages, tools=tools)
        reply = result.choices[0].message
        if not reply.tool_calls:
            print(reply.content)
            return

        messages.append(cast(ChatCompletionMessageParam, reply))
        for call in reply.tool_calls:
            function = functions[call.function.name]
            value = function(**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(value)})

    raise RuntimeError("Maximum iterations reached without completion.")


if __name__ == "__main__":
    with OpenAI() as client:
        run(client)
