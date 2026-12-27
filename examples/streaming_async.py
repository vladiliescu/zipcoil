"""Stream the reply and handle each swatch as soon as it's saved.

The callback prints each SVG path as it arrives. A gallery could use
that path to display the first swatch while the agent creates the second,
without waiting for the model to finish describing the palette.
"""

import asyncio
import os
from pathlib import Path
from typing import Literal
from uuid import uuid4

from openai import AsyncOpenAI

from zipcoil import AsyncAgent, ToolResult, ToolResultEvent, tool

OUTPUT_DIR = Path("generated_swatches")
COLORS = {"coral": "#ff7f50", "teal": "#008080", "violet": "#8a2be2"}


@tool
async def create_swatch(color: Literal["coral", "teal", "violet"]) -> ToolResult:
    """Create a local SVG image of a solid color swatch.

    Args:
        color: The swatch color.
    """
    OUTPUT_DIR.mkdir(exist_ok=True)
    path = (OUTPUT_DIR / f"{color}-{uuid4().hex}.svg").resolve()
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="240" height="160">'
        f'<rect width="240" height="160" fill="{COLORS[color]}"/>'
        "</svg>"
    )
    await asyncio.to_thread(path.write_text, svg, encoding="utf-8")
    # The model only needs confirmation. The local file path stays with the app.
    return ToolResult(content=f"Created a {color} swatch.", data={"image_path": str(path)})


async def on_tool_result(event: ToolResultEvent) -> None:
    if event.data is not None:
        print(f"\nImage ready: {event.data['image_path']}", flush=True)


async def main() -> None:
    async with AsyncOpenAI() as client:
        agent = AsyncAgent(model=os.getenv("OPENAI_MODEL", "gpt-4o"), client=client, tools=[create_swatch])
        stream = await agent.run(
            [
                {
                    "role": "user",
                    "content": "Make teal and violet swatches for a book cover and briefly describe the palette.",
                }
            ],
            stream=True,
            # AsyncAgent awaits the callback before starting the next tool call.
            on_tool_result=on_tool_result,
            # We only need each path once, so skip collecting events in stream.tool_results.
            no_tool_results=True,
        )
        async for chunk in stream:
            for choice in chunk.choices:
                text = choice.delta.content
                if text:
                    print(text, end="", flush=True)
        print()


if __name__ == "__main__":
    asyncio.run(main())
