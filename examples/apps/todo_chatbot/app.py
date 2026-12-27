import os

from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from zipcoil import Agent, tool


def create_agent(client: OpenAI) -> Agent:
    tasks: list[tuple[str, bool]] = []

    @tool
    def add_task(title: str) -> str:
        """Add a task to the to-do list.

        Args:
            title: The task's title.
        """
        title = title.strip()
        if not title:
            return "A task needs a title."
        tasks.append((title, False))
        return f"Added task {len(tasks)}: {title}."

    @tool
    def list_tasks() -> str:
        """List all tasks with their IDs and completion status."""
        if not tasks:
            return "Your to-do list is empty."
        return "\n".join(
            f"{task_id}. [{'x' if done else ' '}] {title}" for task_id, (title, done) in enumerate(tasks, start=1)
        )

    @tool
    def complete_task(task_id: int) -> str:
        """Mark a task as done.

        Args:
            task_id: The ID shown by add_task or list_tasks.
        """
        if not 1 <= task_id <= len(tasks):
            return f"Task {task_id} was not found."
        title, done = tasks[task_id - 1]
        if done:
            return f"Task {task_id} is already done: {title}."
        tasks[task_id - 1] = (title, True)
        return f"Completed task {task_id}: {title}."

    return Agent(
        model=os.environ["AZURE_OPENAI_DEPLOYMENT"],
        client=client,
        tools=[add_task, list_tasks, complete_task],
    )


def run(client: OpenAI) -> None:
    agent = create_agent(client)
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "system",
            "content": (
                "You manage the user's to-do list. Use the tools to add, list, and complete tasks. "
                "Use task IDs and ask for clarification when needed. Keep replies short."
            ),
        }
    ]
    print("To-do chatbot. Type 'quit' to exit. Tasks are not saved.")
    while True:
        try:
            text = input("You: ").strip()
        except EOFError:
            print()
            break
        if text.lower() == "quit":
            break
        if not text:
            continue
        messages.append({"role": "user", "content": text})
        result = agent.run(messages)
        message = result.choices[0].message
        reply = message.content or message.refusal
        if not reply:
            raise RuntimeError("The model returned an empty reply.")
        messages.append({"role": "assistant", "content": reply})
        print(f"Assistant: {reply}")


if __name__ == "__main__":
    with OpenAI(
        api_key=os.environ["AZURE_OPENAI_API_KEY"],
        base_url=os.environ["AZURE_OPENAI_ENDPOINT"],
    ) as client:
        run(client)
