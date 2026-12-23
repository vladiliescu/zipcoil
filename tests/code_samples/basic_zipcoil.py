"""Weather and arithmetic with Zipcoil. Compare with basic_openai.py."""

import os

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from zipcoil import Agent, tool

PROMPT = "Use both tools to tell me the weather in Paris and calculate 15 * 23."


@tool
def get_weather(city: str) -> str:
    """Get a sample temperature for a city."""
    return f"It's 20 degrees Celsius in {city}."


@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b


def run(client: OpenAI) -> None:
    model = os.getenv("OPENAI_MODEL", "gpt-4o")
    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": PROMPT}]

    agent = Agent(model=model, client=client, tools=[get_weather, multiply])
    result = agent.run(messages=messages)
    reply = result.choices[0].message
    print(reply.content)


if __name__ == "__main__":
    with OpenAI() as client:
        run(client)
