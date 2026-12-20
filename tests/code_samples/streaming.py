"""Stream the model's answer, then use the numbers behind it.

The end user can read the greenhouse summary as it arrives. Once the stream
ends, the app can use the exact statistics in stream.tool_results to
draw a chart, even if the model rounds the numbers or leaves some out.
"""

import os
from statistics import mean

from openai import OpenAI

from zipcoil import Agent, ToolResult, tool


@tool
def analyze_readings(values: list[float]) -> ToolResult:
    """Calculate summary statistics for a non-empty list of readings.

    Args:
        values: Numeric readings to analyze.
    """
    average = mean(values)
    minimum = min(values)
    maximum = max(values)
    # The model gets a text summary. The app also gets the values as numbers.
    return ToolResult(
        content=f"{len(values)} readings: mean {average}, minimum {minimum}, maximum {maximum}.",
        data={"sample_count": len(values), "mean": average, "minimum": minimum, "maximum": maximum},
    )


def main() -> None:
    with OpenAI() as client:
        agent = Agent(model=os.getenv("OPENAI_MODEL", "gpt-4o"), client=client, tools=[analyze_readings])
        stream = agent.run(
            [
                {
                    "role": "user",
                    "content": (
                        "My greenhouse temperatures were 16, 21, 19, and 24 degrees. "
                        "What's the average, and how wide is the range?"
                    ),
                }
            ],
            stream=True,
        )
        for chunk in stream:
            for choice in chunk.choices:
                text = choice.delta.content
                if text:
                    print(text, end="", flush=True)
        print()

        # Zipcoil collects results as you iterate. After the loop, every completed call is here.
        for event in stream.tool_results:
            print(f"{event.tool_name}: {event.status}, data={event.data}")


if __name__ == "__main__":
    main()
