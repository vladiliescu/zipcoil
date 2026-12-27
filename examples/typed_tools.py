"""Weather and arithmetic with typed tool arguments."""

import os
from enum import Enum
from typing import Literal

from openai import OpenAI

from zipcoil import Agent, tool


@tool
def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> str:
    """Get the temperature for a city.

    Args:
        city: City name.
        unit: Temperature scale.
    """
    temperature = 20.0
    if unit == "fahrenheit":
        temperature = temperature * 9 / 5 + 32
    return f"The temperature in {city} is {temperature:g}°{unit[0].upper()}."


class MathOp(Enum):
    ADD = 1
    SUBTRACT = 2
    MULTIPLY = 3
    DIVIDE = 4


@tool
def calculate(x: float, y: float, operation: MathOp) -> float:
    """Perform a mathematical calculation.

    Args:
        x: First operand.
        y: Second operand.
        operation: Operation to perform (add, subtract, multiply, divide)
    """
    operations = {
        MathOp.ADD: lambda: x + y,
        MathOp.SUBTRACT: lambda: x - y,
        MathOp.MULTIPLY: lambda: x * y,
        MathOp.DIVIDE: lambda: x / y if y != 0 else float("inf"),
    }
    return operations[MathOp(operation)]()


def main() -> None:
    with OpenAI() as client:
        agent = Agent(model=os.getenv("OPENAI_MODEL", "gpt-4o"), client=client, tools=[get_weather, calculate])
        result = agent.run(
            [
                {
                    "role": "user",
                    "content": "What's the weather like in Paris? Also calculate 15 * 23.",
                }
            ]
        )
        print(result.choices[0].message.content)


if __name__ == "__main__":
    main()
