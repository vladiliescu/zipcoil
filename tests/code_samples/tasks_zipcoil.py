"""Add two tasks with Zipcoil. Compare with tasks_openai.py.

One task already exists. Stream the reply and print a link for each new task.
"""

import os
from uuid import uuid4

from openai import OpenAI

from zipcoil import Agent, ToolResult, tool

PROMPT = (
    "Add 'Draft release notes' and 'Update changelog' to my to-do list. "
    "Use those exact titles, try each once and tell me which tasks you added."
)


def run(client: OpenAI) -> None:
    tasks = {uuid4().hex: "Update changelog"}

    @tool(strict=False, validate=True)
    def create_task(title: str) -> ToolResult:
        """Add a task to the list."""
        if title in tasks.values():
            raise ValueError("Task already exists.")
        task_id = uuid4().hex
        tasks[task_id] = title
        return ToolResult(content=f"Created task '{title}'.", data={"task_id": task_id})

    agent = Agent(model=os.getenv("OPENAI_MODEL", "gpt-4o"), client=client, tools=[create_task])
    stream = agent.run([{"role": "user", "content": PROMPT}], stream=True)
    for chunk in stream:
        for choice in chunk.choices:
            if choice.delta.content:
                print(choice.delta.content, end="", flush=True)
    print()

    for event in stream.tool_results:
        if event.data:
            task_id = str(event.data["task_id"])
            print(f"{tasks[task_id]}: /tasks/{task_id}")


if __name__ == "__main__":
    with OpenAI() as client:
        run(client)
