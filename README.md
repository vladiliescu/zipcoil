# Zipcoil

**Zipcoil** is a lightweight Python library for building agents with the OpenAI SDK.
It makes it easy for you to turn Python functions into tools and let Zipcoil run the tool-calling loop.
You get **the model's answer and the results of each tool call**.

[Quick Start](#quick-start) · [Tool results](#structured-tool-results) · [Streaming](#streaming-output) · [Async](#async) · [Azure OpenAI](#azure-openai) · [Examples](#examples) · [API reference](#api-reference)

## Why Zipcoil?

Building AI agents that can use tools typically involves

- Converting Python functions to OpenAI's JSON schema format 😕
- Keeping track of tool calls and their corresponding results 🙁
- Managing multiple rounds of tool calls and model responses ☹️
- Dealing with malformed arguments, exceptions, and other edge cases 😣

Zipcoil takes care of that boilerplate.

- **Define tools in Python.** Decorate ordinary Python functions with `@tool`. Zipcoil builds the schema from [type hints](#type-support) and docstrings.
- **Let the agent handle the loop.** Zipcoil executes the requested tools, handles errors, and sends results back to the model until it has an answer.
- **Use the results in your app.** React as each tool finishes, inspect the results after the run, or do both.

Your application often needs more than the model's final answer. A tool that generates an image, creates a database record, or searches a document can return a short summary to the model while giving your application direct access to the image URL, record ID, or source references. That's what [structured tool results](#structured-tool-results) are for.

Zipcoil works with the Chat Completions API on OpenAI and Azure OpenAI, with sync and async clients. Your application owns conversation storage and workflow orchestration. The Responses API isn't supported yet.

## Installation

Zipcoil requires Python 3.11 or higher.

```bash
pip install zipcoil
```

## Quick Start

Set `OPENAI_API_KEY` in your environment, then define a tool and give it to an agent.

```python
from openai import OpenAI
from zipcoil import Agent, tool


@tool
def add(a: int, b: int) -> int:
    """Add two numbers.

    Args:
        a: First number.
        b: Second number.
    """
    return a + b


agent = Agent(model="gpt-4o", client=OpenAI(), tools=[add])
messages = [{"role": "user", "content": "What's 17 + 25?"}]
result = agent.run(messages)

print(result.choices[0].message.content)
```

If the model requests `add(17, 25)`, Zipcoil runs the function and sends
`"42"` back to the model. `agent.run()` returns the model's final response.

You can inspect the generated schema with `add.tool_schema`. In the
[weather and calculator example](tests/code_samples/simple.py),
`Literal["celsius", "fahrenheit"]` gives the model two choices for the unit.
The calculator's `MathOp` enum gives it four integer choices. When the model
sends `3`, the tool uses `MathOp(operation)` to get `MathOp.MULTIPLY`.

## Structured tool results

Return a `ToolResult` to give the model and your application different
information. Zipcoil sends only `content` to the model. Your application
can also read `data`.

Here are a few examples of how you might use `content` and `data` in your own tools.

| Tool | What the model receives in `content` | What your app can use from `data` |
| --- | --- | --- |
| Create a task | Confirmation with the task title | Task ID for a link |
| Generate an image | A description of the image | URL and dimensions for a preview |
| Search documents | Relevant passages | Document IDs and URLs for citations |
| Generate a report | A summary of the findings | File path for a download |

A plain dictionary goes to the model as text, including all its fields.

Zipcoil supports two consumption scenarios

### A. Process tool results after execution

Suppose a user asks your to-do app to add two tasks. The model can confirm
both in one reply, but your app needs each task's ID to build a link to it.

By default, Zipcoil adds one event per tool call to `result.tool_results`.
Each call to `create_task` puts the task's ID and title in `event.data`.

```python
from openai import OpenAI
from zipcoil import Agent, ToolResult, tool

tasks: dict[int, str] = {}


@tool
def create_task(title: str) -> ToolResult:
    """Add a task to the list."""
    task_id = len(tasks) + 1
    tasks[task_id] = title
    return ToolResult(
        content=f"Created task '{title}'.",
        data={"task_id": task_id, "title": title},
    )


agent = Agent(model="gpt-4o", client=OpenAI(), tools=[create_task])
result = agent.run(
    [{"role": "user", "content": "Add 'Draft release notes' and 'Update changelog' to my to-do list."}]
)

print(result.choices[0].message.content)
for event in result.tool_results:
    if event.data:
        print(f"{event.data['title']} → /tasks/{event.data['task_id']}")
```

[tool_results.py](tests/code_samples/tool_results.py) uses the IDs to look up
the original records.

### B. React to tool results immediately

In an interactive app, you might want to show the first image while the
agent is still working on the second. Pass a callback to `on_tool_result`.
Zipcoil calls it after each tool finishes, before the next tool or model request.

Here your application supplies `generate_image` and `display_image`. For a
runnable version that creates SVG files locally, see
[streaming_async.py](tests/code_samples/streaming_async.py).

```python
from openai import OpenAI
from zipcoil import Agent, ToolResult, ToolResultEvent, tool


@tool
def create_image(prompt: str) -> ToolResult:
    """Generate an image from a description."""
    image = generate_image(prompt)
    return ToolResult(
        content=f"Created an image of {prompt}.",
        data={"url": image.url, "width": image.width, "height": image.height},
    )


def on_result(event: ToolResultEvent) -> None:
    if event.tool_name == "create_image" and event.data:
        display_image(event.data["url"])


agent = Agent(model="gpt-4o", client=OpenAI(), tools=[create_image])
image_messages = [{"role": "user", "content": "Draw two views of the same lighthouse, one at dawn and one at dusk."}]
result = agent.run(image_messages, on_tool_result=on_result)
```

Both consumption patterns work together. You can show each preview in the
callback and later use `result.tool_results` to save the gallery.

### Controlling memory retention

The completion or stream keeps the results of every tool call in memory.
For long runs or large payloads, use `no_tool_results=True` to skip collection.
The callback still runs and `.tool_results` stays empty.

```python
result = agent.run(image_messages, on_tool_result=on_result, no_tool_results=True)
```

## Streaming Output

To show images as they're ready and stream the model's commentary, use the
same image tool and callback with `stream=True`.

```python
stream = agent.run(
    [{"role": "user", "content": "Design three posters for a rooftop jazz concert. Which one would you pick?"}],
    stream=True,
    on_tool_result=on_result,
)

for chunk in stream:
    for choice in chunk.choices:
        if choice.delta.content:
            print(choice.delta.content, end="", flush=True)

print(f"\nCompleted {len(stream.tool_results)} tool calls.")
```

The stream yields only OpenAI `ChatCompletionChunk` objects. Its
`tool_results` list starts empty and grows as you consume the stream. If you
stop early, you'll see only the calls that have finished so far.

## Async

Use `AsyncAgent` with `AsyncOpenAI` to run your agent asynchronously.

You can mix synchronous and asynchronous tools in the same agent. The
[`create_task` function from earlier](#a-process-tool-results-after-execution)
works as-is, without having to rewrite it as `async def`.

The same applies to callbacks. In the example below, you can define `show_progress` with either
`def` or `async def`.

```python
import asyncio

from openai import AsyncOpenAI
from zipcoil import AsyncAgent, ToolResultEvent


def show_progress(event: ToolResultEvent) -> None:
    print(event.tool_name, event.status)


async def main() -> None:
    async with AsyncOpenAI() as client:
        agent = AsyncAgent(model="gpt-4o", client=client, tools=[create_task])
        messages = [{"role": "user", "content": "Create a task to review the release notes."}]
        result = await agent.run(messages, on_tool_result=show_progress)
        print(result.choices[0].message.content)


asyncio.run(main())
```

For streaming, use `stream = await agent.run(messages, stream=True)`, then
`async for chunk in stream`. Read `stream.tool_results` the same way as in sync code.

`AsyncAgent` awaits async tools and callbacks. Synchronous ones run inline,
so blocking I/O in them will block the event loop.

## Azure OpenAI

Set `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_API_VERSION`,
and `AZURE_OPENAI_DEPLOYMENT` in your environment. Reusing `add` and `messages`
from [Quick Start](#quick-start):

```python
import os

from openai import AzureOpenAI
from zipcoil import Agent

client = AzureOpenAI(
    api_key=os.environ["AZURE_OPENAI_API_KEY"],
    azure_endpoint=os.environ["AZURE_OPENAI_ENDPOINT"],
    api_version=os.environ["AZURE_OPENAI_API_VERSION"],
)
agent = Agent(model=os.environ["AZURE_OPENAI_DEPLOYMENT"], client=client, tools=[add])
result = agent.run(messages)
print(result.choices[0].message.content)
```

Pass your **deployment name** as `model`. It can, of course, differ from the underlying model
name. The SDK client handles authentication, endpoints, and API versions.

For async Azure usage, pass an `AsyncAzureOpenAI` client to `AsyncAgent` with the same configuration.

## Examples

These scripts make Chat Completions requests using `OPENAI_API_KEY`. For Azure, use the [Azure client and deployment name](#azure-openai).

Try the task example from the repository root.

```bash
uv run tests/code_samples/tool_results.py
```

| Example | What you'll see |
| --- | --- |
| [simple.py](tests/code_samples/simple.py) | Define weather and calculator tools with `str`, `Literal`, `float`, and `Enum` parameters. |
| [simple_async.py](tests/code_samples/simple_async.py) | Combine an async file read with a synchronous word count. |
| [tool_results.py](tests/code_samples/tool_results.py) | Look up each task by its ID in `result.tool_results`, even when the model replies with a single confirmation. |
| [streaming.py](tests/code_samples/streaming.py) | Stream a greenhouse summary, then read the exact statistics from `stream.tool_results` without parsing the reply. |
| [streaming_async.py](tests/code_samples/streaming_async.py) | Use `on_tool_result` to print each SVG path as soon as the swatch is saved in `generated_swatches/`. Skip collection with `no_tool_results=True`. |

## Advanced Usage

### Strict Mode

`@tool` uses `strict=True` by default, following [OpenAI's recommendation](https://developers.openai.com/api/docs/guides/function-calling#strict-mode).
OpenAI recommends strict mode but does not require it for Chat Completions tool calls.

Strict mode constrains the model's arguments to the generated schema. For example,
an `int` parameter must receive a JSON integer. With `strict=False`, OpenAI still
receives the schema and tries to follow it, but may supply a wrong type or omit an
argument. Zipcoil checks input annotations for strict-mode compatibility when
the function is decorated. It checks that tool arguments form a valid JSON
object, but doesn't enforce Python type annotations at runtime.

#### Dictionaries

A function accepting `dict[str, int]` might receive `{"apples": 2, "oranges": 3}`
on one call and `{"books": 4}` on another. Its keys are not known when the function
is decorated.

OpenAI's strict mode requires object schemas to declare every permitted key and
forbid additional keys. Forbidding additional keys without declaring any would
allow only an empty dictionary, which would not describe this function correctly.

Use non-strict mode for dictionary inputs.

```python
@tool(strict=False)
def total(values: dict[str, int]) -> int:
    """Add the supplied values."""
    return sum(values.values())
```

In this example, Zipcoil exposes `values` as an object accepting any string key, with integer
values. Dictionary values can also have supported list, union, or dictionary
annotations; Zipcoil exposes them recursively. JSON object keys are always
strings, so use string keys in your dictionary annotations. Zipcoil does not
convert keys into other Python types.

#### Lists

`list[int]` describes each element as an integer and works in strict mode. A bare
`list` specifies no element type: it might contain `[2, "hello", None]`, or nested
lists and dictionaries. Its schema allows any JSON value as an element, which
requires non-strict mode:

```python
@tool(strict=False)
def count(values: list) -> int:
    """Count the supplied values."""
    return len(values)
```

If you know the possible element types, use an annotation such as
`list[int | str | None]` and keep strict mode.

#### Any

`Any` allows any JSON value: a number, string, boolean, null, list, or object.
Zipcoil describes it with an empty schema, `{}`, which places no restrictions on
the value. This requires non-strict mode:

```python
from typing import Any

@tool(strict=False)
def echo(value: Any) -> Any:
    """Return the supplied value unchanged."""
    return value
```

Set `strict=False` on a tool when any input is `Any`, a dictionary, or a bare list,
including inside another list or union. For example, `list[dict[str, int]]` and
`list[Any]` also need it. With `strict=True`, Zipcoil raises `ValueError` when the
function is decorated, naming the tool and parameter and recommending
`@tool(strict=False)`. This happens before any API request.

The setting applies to **all arguments of that tool**. Other tools select their
own strict setting independently.

These restrictions concern inputs from the model. A tool can return a dictionary
or list, or have an `Any` return annotation, regardless of its strict setting.

### Complex Type Support

Zipcoil supports various Python types including enums, string literals, optionals, and unions:

```python
from enum import Enum
from typing import Optional, List, Dict

class Priority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3

@tool(strict=False)
def create_task(
    title: str,
    description: Optional[str],
    priority: Priority,
    tags: List[str],
    metadata: Dict[str, str]
) -> str:
    """Create a new task.

    Args:
        title: Task title
        description: Optional task description
        priority: Task priority level
        tags: List of tags for the task
        metadata: Additional metadata as key-value pairs
    """
    return f"Created task '{title}' with priority {Priority(priority).name}"
```

This example uses `strict=False` because `metadata` is a dictionary. Enum arguments
arrive as their JSON values, so `Priority(priority)` converts the value to an enum.

### Error Handling

Zipcoil automatically handles tool execution errors:

```python
@tool
def divide_numbers(a: float, b: float) -> float:
    """Divide two numbers.

    Args:
        a: Numerator
        b: Denominator
    """
    if b == 0:
        raise ValueError("Cannot divide by zero")
    return a / b

# The agent sends a safe error message without the exception text.
```

### Custom Agent Configuration

You can pass additional parameters to the underlying OpenAI API:

```python
result = agent.run(
    messages=messages,
    temperature=0.7,
    max_completion_tokens=1000,
    max_iterations=5  # Limit tool calling iterations
)
```

### Streaming Output

Set `stream=True` to get a chunk stream compatible with `chat.completions.create(stream=True)`.
Zipcoil still handles tool calls between streamed model turns. Using the synchronous `agent` and `messages` from [Quick Start](#quick-start):

```python
stream = agent.run(messages=messages, stream=True)
for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

For `AsyncAgent`, `await agent.run(..., stream=True)` and then `async for chunk in stream: ...`.


## Type Support

Zipcoil automatically converts Python types to OpenAI's JSON schema:

| Python Type | JSON Schema Type | Notes |
|-------------|------------------|--------|
| `str` | `string` | |
| `int` | `integer` | |
| `float` | `number` | |
| `bool` | `boolean` | |
| `list[T]` | `array` with `items` | Describes element type recursively |
| `list` | `array` with unrestricted `items` | Requires `strict=False` |
| `dict[str, T]` | `object` with typed `additionalProperties` | Requires `strict=False`; describes values recursively |
| `dict` | `object` with unrestricted `additionalProperties` | Requires `strict=False` |
| `Any` | Empty schema (`{}`), allowing any JSON value | Requires `strict=False` |
| `Optional[T]`, `T \| None` | `anyOf` for T and `null` | Also allows null for nullable enums |
| `Union[T, U]`, `T \| U` | `anyOf` | Describes each alternative recursively |
| `Enum` | Primitive type with `enum` | Extracts enum values |

## API Reference

### `@tool` Decorator

Use `@tool`, `@tool()`, or `@tool(strict=True)` for strict mode. Use
`@tool(strict=False)` for non-strict mode. Both forms support synchronous and
asynchronous functions. See [Strict Mode](#strict-mode) for the tradeoffs and
dictionary/list examples.

Converts a Python function into an OpenAI tool. The function should:
- Have type hints for all parameters
- Have a docstring with Google-style Args section

Example:

```python
@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get the current weather for a city.

    Args:
        city: The name of the city
        unit: Temperature unit (celsius or fahrenheit)
    """
    return f"The weather in {city} is 22°{unit[0].upper()}"
```

### `Agent` and `AsyncAgent` Classes

```python
Agent(
    model: Uniont[str, ChatModel],
    client: OpenAI,
    tools: Iterable[ToolProtocol]
)

AsyncAgent(
    model: Union[str, ChatModel],
    client: AsyncOpenAI,
    tools: Iterable[Union[ToolProtocol, AsyncToolProtocol]]
)
```

The main abstraction of the agentic event loop. It will take in a model name (more on this below), an OpenAI or AzureOpenAI client, and a list of tools decorated with the `@tool` decorator.

While `Agent` will accept only sync tools and will reject async ones, `AsyncAgent` will accept both sync and async tools and will `await` async tools. Use `@tool` for both sync and async functions.

Note: As opposed to standard OpenAI usage, Zipcoil associates the model with an agent to avoid having to specify it every time you call `run`.

#### `Agent.run()`

Runs the agentic loop, calling all tools as needed and iterating until the underlying model doesn't need to call any tools anymore, until it's ready to return a ChatCompletion.

**Parameters:**
- `max_iterations`: Maximum number of tool calling iterations (default: 10)
- `stream`: When `True`, `run()` returns streamed `ChatCompletionChunk` objects (default: `False`)
- `on_tool_result`: Optional per-run async observer for `AsyncAgent.run` tool results
- All other parameters are passed through to OpenAI's chat completion API
- Return type:
  - `stream=False`: OpenAI [ChatCompletion](https://platform.openai.com/docs/api-reference/chat/object)
  - `stream=True`: chunk stream compatible with `chat.completions.create(stream=True)`

## Error Handling

Zipcoil handles several types of errors gracefully:

1. **Tool execution errors**: Caught and reported to the model without raw exception text
2. **JSON parsing errors**: Invalid tool arguments are reported to the model
3. **Missing tools**: Requests for non-existent tools return error messages
4. **Iteration limits**: Prevents infinite loops with configurable max iterations

## Contributing

Development setup:

```bash
# Install development dependencies
uv sync --group dev

# Run tests
uv run pytest

# Format code
uv run ruff format src/ tests/

# Run checks
just check
```

## Requirements

- Python 3.11+
- OpenAI Python library (≥1.95.1)
- docstring-parser (≥0.16)

## License

Copyright (c) 2025-2026 Vlad Iliescu.

This project is open-source, licensed under the Apache License, Version 2.0 - see the [LICENSE](LICENSE) file for details.

---
