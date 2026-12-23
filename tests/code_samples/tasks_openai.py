"""Add two tasks with the OpenAI SDK. Compare with tasks_zipcoil.py.

One task already exists. Stream the reply and print a link for each new task.
"""

import os
from typing import cast
from uuid import uuid4

from openai import OpenAI
from openai.types.chat import ChatCompletionMessage, ChatCompletionMessageParam, ChatCompletionToolParam
from pydantic import BaseModel, ValidationError

PROMPT = (
    "Add 'Draft release notes' and 'Update changelog' to my to-do list. "
    "Use those exact titles, try each once and tell me which tasks you added."
)


class TaskArgs(BaseModel, extra="forbid", strict=True):
    title: str


# Validate each call separately so one bad argument doesn't interrupt the stream.
CREATE_TASK: ChatCompletionToolParam = {
    "type": "function",
    "function": {
        "name": "create_task",
        "description": "Add a task to the list.",
        "parameters": TaskArgs.model_json_schema(),
        "strict": False,
    },
}


def stream_reply(client: OpenAI, messages: list[ChatCompletionMessageParam]) -> ChatCompletionMessage:
    model = os.getenv("OPENAI_MODEL", "gpt-4o")
    with client.chat.completions.stream(model=model, messages=messages, tools=[CREATE_TASK]) as stream:
        for event in stream:
            if event.type == "content.delta":
                print(event.delta, end="", flush=True)
        choice = stream.get_final_completion().choices[0]

    if choice.finish_reason not in ("stop", "tool_calls"):
        raise RuntimeError(f"Unexpected finish reason: {choice.finish_reason}")
    return choice.message


def run(client: OpenAI) -> None:
    tasks = {uuid4().hex: "Update changelog"}
    created: list[str] = []

    def create_task(title: str) -> str:
        if title in tasks.values():
            raise ValueError("Task already exists.")
        task_id = uuid4().hex
        tasks[task_id] = title
        return task_id

    messages: list[ChatCompletionMessageParam] = [{"role": "user", "content": PROMPT}]
    for _ in range(10):
        reply = stream_reply(client, messages)
        if not reply.tool_calls:
            break

        messages.append(cast(ChatCompletionMessageParam, reply))
        for call in reply.tool_calls:
            if call.type != "function" or call.function.name != "create_task":
                content = "Error: unknown tool."
            else:
                try:
                    args = TaskArgs.model_validate_json(call.function.arguments)
                    created.append(create_task(args.title))
                    content = f"Created task '{args.title}'."
                except ValidationError:
                    content = "Error: expected a single string argument named 'title'."
                except ValueError:
                    content = "Error: tool execution failed."
            messages.append({"role": "tool", "tool_call_id": call.id, "content": content})
    else:
        raise RuntimeError("Maximum iterations reached without completion.")

    print()
    for task_id in created:
        print(f"{tasks[task_id]}: /tasks/{task_id}")


if __name__ == "__main__":
    with OpenAI() as client:
        run(client)
