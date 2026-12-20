"""Look up newly created tasks using the IDs in result.tool_results.

The model can say "I added both tasks" in a single reply. Your app still
gets the ID of each task directly from create_task, so it can find the
right records even when two tasks share a title.
"""

import os
from uuid import uuid4

from openai import OpenAI

from zipcoil import Agent, ToolResult, tool

tasks: dict[str, str] = {}


@tool
def create_task(title: str) -> ToolResult:
    """Add a task to the to-do list.

    Args:
        title: The task's title.
    """
    task_id = uuid4().hex
    tasks[task_id] = title
    # The model gets the confirmation in content. The ID in data stays with the app.
    return ToolResult(content=f"Created task: {title}.", data={"task_id": task_id})


def main() -> None:
    with OpenAI() as client:
        agent = Agent(model=os.getenv("OPENAI_MODEL", "gpt-4o"), client=client, tools=[create_task])
        result = agent.run(
            [{"role": "user", "content": "Add 'buy potting soil' and 'repair the garden gate' to my to-do list."}]
        )
        print(result.choices[0].message.content)

        # Zipcoil collects one event per tool call by default, even without a callback.
        for event in result.tool_results:
            if event.data is not None:
                task_id = str(event.data["task_id"])
                print(f"Saved task {task_id}: {tasks[task_id]}")


if __name__ == "__main__":
    main()
