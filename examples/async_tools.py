"""Combine an async file-reading tool with a synchronous text tool."""

import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from openai import AsyncOpenAI

from zipcoil import AsyncAgent, tool


@tool
def count_words(text: str) -> int:
    """Count the words in text.

    Args:
        text: Text to count.
    """
    return len(text.split())


async def main() -> None:
    with TemporaryDirectory() as directory:
        note_path = Path(directory) / "note.txt"
        note_path.write_text("Bring the folding chairs and pick up lemonade for the garden party.", encoding="utf-8")

        @tool
        async def read_note() -> str:
            """Read the note."""
            return await asyncio.to_thread(note_path.read_text, encoding="utf-8")

        async with AsyncOpenAI() as client:
            # AsyncAgent awaits read_note and calls count_words directly, without an async wrapper.
            agent = AsyncAgent(model=os.getenv("OPENAI_MODEL", "gpt-4o"), client=client, tools=[read_note, count_words])

            # The model can pass the text returned by read_note to count_words in the same run.
            result = await agent.run(
                [
                    {
                        "role": "user",
                        "content": "What does my note say, and how many words does it have?",
                    }
                ]
            )
            print(result.choices[0].message.content)


if __name__ == "__main__":
    asyncio.run(main())
