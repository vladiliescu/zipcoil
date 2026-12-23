# Zipcoil

Zipcoil is a lightweight Python library that handles the tool-calling loop for the OpenAI SDK. You provide the client and the Python functions you want the model to use. When you run it, you get the model's response along with the results of each tool call.

[Quick Start](#quick-start) · [Tool results](#structured-tool-results) · [Streaming](#streaming-output) · [Async](#async) · [Azure OpenAI](#azure-openai) · [Examples](#examples) · [API reference](#api-reference)

## Why Zipcoil?

Writing a tool-calling loop with the OpenAI SDK is fairly straightforward albeit a tad verbose.
There's a bit more to it once you want to stream replies,
[validate arguments](#runtime-argument-validation), and handle several
tool calls in a single response.


Zipcoil allows you to:

- **Define tools in Python.** Decorate ordinary Python functions with `@tool`. Zipcoil builds the schema from [type hints](#type-support) and docstrings.
- **Let the agent handle the loop.** Zipcoil executes the requested tools, handles errors, and sends results back to the model until it has an answer.
- **Use the results in your app.** React as each tool finishes, inspect the results after the run, or do both.

For example, take two functions, `get_weather` and `multiply`. Here's how you'd use them [with the OpenAI SDK][basic-openai] (60 LOC) and [with Zipcoil][basic-zipcoil] (37 LOC). The functions are identical apart from the `@tool` decorator. There are other examples [here][code-samples].

One of my design goals was allowing you to use your existing OpenAI clients and messages. You decide how to store conversations and where tool calling fits into your workflow. If you [stream replies](#streaming-output), your code still receives the OpenAI SDK's `ChatCompletionChunk` objects.

Zipcoil works with the Chat Completions API on OpenAI and Azure OpenAI, with sync and async clients. The Responses API isn't supported yet.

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
[weather and calculator example][simple],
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

Zipcoil creates a [`ToolResultEvent`](#toolresult-and-toolresultevent) for
each tool call. It records which tool ran, whether the call succeeded or
failed, the text sent to the model, and any `data` returned for your app.

You can inspect events after the run, handle them as each call finishes,
or do both.

That being said, Zipcoil supports two consumption scenarios.

### A. Process tool results after execution

Suppose a user asks your to-do app to add two tasks. The model can confirm
both in one reply, but your app needs each task's ID to build a link to it.

By default, Zipcoil collects these events in `result.tool_results`.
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

[tool_results.py][tool-results] uses the IDs to look up the original records.

What if one of the tasks already exists? The model needs a result for each call,
but the app only needs the ID of the new task. Here's how that works
[with the OpenAI SDK][tasks-openai] (90 LOC) and [with Zipcoil][tasks-zipcoil] (47 LOC 😱).
Both versions [validate arguments](#runtime-argument-validation) before creating
a task and [stream the reply](#streaming-output).

### B. React to tool results immediately

In an interactive app, you might want to show the first image while the
agent is still working on the second. Pass a callback to `on_tool_result`.
Zipcoil calls it after each tool finishes, before the next tool or model request.

Here your application supplies `generate_image` and `display_image`. For a
runnable version that creates SVG files locally, see
[streaming_async.py][streaming-async].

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

By default, the `tool_results` list keeps the results of every tool call in
memory. For long runs or large payloads, pass `no_tool_results=True` to
keep the list empty. Your callback still receives each event.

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

To compare the weather and calculator examples, run these from the repository root:

```bash
uv run tests/code_samples/basic_openai.py
uv run tests/code_samples/basic_zipcoil.py
```

| Example | What you'll see |
| --- | --- |
| [basic_openai.py][basic-openai] and [basic_zipcoil.py][basic-zipcoil] | Get a sample temperature for Paris and multiply 15 by 23. |
| [simple.py][simple] | Let the model choose the temperature unit with `Literal` and the calculator operation with an `Enum`. |
| [simple_async.py][simple-async] | Combine an async file read with a synchronous word count. |
| [tool_results.py][tool-results] | Look up each task by its ID in `result.tool_results`, even when the model replies with a single confirmation. |
| [tasks_openai.py][tasks-openai] and [tasks_zipcoil.py][tasks-zipcoil] | Compare how both versions handle a duplicate task, stream the reply, and print a link to the new task. |
| [streaming.py][streaming] | Stream a greenhouse summary, then read the exact statistics from `stream.tool_results` without parsing the reply. |
| [streaming_async.py][streaming-async] | Use `on_tool_result` to print each SVG path as soon as the swatch is saved in `generated_swatches/`. Set `no_tool_results=True` to keep `stream.tool_results` empty. |

[code-samples]: https://github.com/vladiliescu/zipcoil/tree/main/tests/code_samples
[basic-openai]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/basic_openai.py
[basic-zipcoil]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/basic_zipcoil.py
[simple]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/simple.py
[simple-async]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/simple_async.py
[tool-results]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/tool_results.py
[tasks-openai]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/tasks_openai.py
[tasks-zipcoil]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/tasks_zipcoil.py
[streaming]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/streaming.py
[streaming-async]: https://github.com/vladiliescu/zipcoil/blob/main/tests/code_samples/streaming_async.py

## Advanced Usage

### Strict Mode

`@tool` uses `strict=True` by default, following [OpenAI's recommendation](https://developers.openai.com/api/docs/guides/function-calling#strict-mode).
OpenAI recommends strict mode but does not require it for Chat Completions tool calls.

Strict mode constrains the model's arguments to the generated schema. For example,
an `int` parameter must receive a JSON integer. With `strict=False`, OpenAI still
receives the schema and tries to follow it, but may supply a wrong type or omit an
argument. Zipcoil checks input annotations for strict-mode compatibility when
the function is decorated. It checks that tool arguments form a valid JSON
object, but doesn't enforce Python type annotations at runtime unless you opt in
with `validate=True`.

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

Here, Zipcoil describes `values` as an object with string keys and integer values.
Dictionary values can also have supported list, union, or dictionary
annotations. Zipcoil exposes them recursively. JSON object keys are always
strings, so use string keys in your dictionary annotations. Zipcoil does not
convert keys into other Python types.

#### Lists

`list[int]` describes each element as an integer and works in strict mode.
A bare `list` can contain any JSON value, including nested lists and
dictionaries, so it requires non-strict mode via `@tool(strict=False)`.

```python
@tool(strict=False)
def count(values: list) -> int:
    """Count the supplied values."""
    return len(values)
```

If you know the possible element types, use an annotation such as
`list[int | str | None]` and keep strict mode.

#### Any

`Any` accepts every JSON value, including `null`, lists, and objects.
Zipcoil describes it with an empty schema, `{}`, which places no restrictions on
the value. This requires non-strict mode as well.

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

### Runtime Argument Validation

Use `@tool(validate=True)` to reject invalid arguments before a tool writes data
or performs another action. Validation is off by default and works independently
of the provider's `strict` setting:

```python
@tool(strict=False, validate=True)
def total(values: dict[str, int], multiplier: int = 1) -> int:
    """Add the supplied values and multiply the total."""
    return sum(values.values()) * multiplier
```

Zipcoil compiles a Pydantic argument model once, when the function is decorated.
It rejects incorrect types, missing required parameters, and extra parameters
before executing the function. Python defaults apply to omitted arguments.
The schema sent to OpenAI is unchanged: annotated parameters are still listed
as required, even when Python supplies defaults.

Validation does not coerce arguments. `"42"` and `true` do not satisfy `int`;
JSON integers are accepted for `float`. Lists, string-keyed dictionaries, unions,
nullable values, string literals, and homogeneous primitive-valued enums are
checked recursively. `Any` accepts any JSON value. Bare lists and dictionaries
check only the container type. All three still require `strict=False`.

The function receives the original parsed arguments, not Pydantic's converted
values. Enums therefore still arrive as JSON primitives, not enum instances.
Direct Python calls and tool outputs are not validated.

With `validate=True`, every parameter must have a supported annotation and accept
keyword arguments. Positional-only parameters, `*args`, `**kwargs`, non-string
dictionary keys, mixed-type enums, and unsupported annotations (including
Pydantic models and `Annotated` constraints) raise `ValueError` at decoration time.

### Complex Type Support

You can combine enums, optional values, lists, and dictionaries in one tool.

```python
from enum import Enum
from typing import Optional, List, Dict

class Priority(Enum):
    LOW = 1
    MEDIUM = 2
    HIGH = 3

@tool(strict=False)
def describe_task(
    title: str,
    description: Optional[str],
    priority: Priority,
    tags: List[str],
    metadata: Dict[str, str]
) -> str:
    """Describe a task.

    Args:
        title: Task title
        description: Optional task description
        priority: Task priority level
        tags: List of tags for the task
        metadata: Additional metadata as key-value pairs
    """
    return f"Task '{title}' has priority {Priority(priority).name}"
```

The `metadata` dictionary requires `strict=False`. Enum arguments
arrive as their JSON values, so `Priority(priority)` converts the value to an enum.

### Error Handling

If a tool raises an exception, Zipcoil sends a generic error message to the
model and creates a [`ToolResultEvent`](#toolresult-and-toolresultevent) with
`status="error"`. The same applies to malformed arguments and unknown tools.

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
```

For a zero denominator, the event's `content` is `"Error: tool execution failed."`.
The original exception text is kept out of the conversation. You can inspect
errors alongside successes in `tool_results` or handle them in `on_tool_result`.

With `validate=True`, Zipcoil skips the invalid call and sends feedback such as
`"Error: invalid tool arguments for parameter 'values'[*]; expected an integer."`
The `[*]` hides dictionary keys. Feedback can include list indices but never
raw input values or exception details. Other calls and callbacks still run,
and the model can supply corrected arguments on its next turn, within
`max_iterations`. A `ValidationError` raised inside the tool is still a generic
execution failure.

### Custom Agent Configuration

Pass model options alongside Zipcoil's iteration limit.

```python
result = agent.run(
    messages=messages,
    temperature=0.7,
    max_completion_tokens=1000,
    max_iterations=5,
)
```

## Type Support

Zipcoil converts parameter type hints to JSON Schema when you decorate a tool.

| Python Type | JSON Schema Type | Notes |
|-------------|------------------|--------|
| `str` | `string` | |
| `int` | `integer` | |
| `float` | `number` | |
| `bool` | `boolean` | |
| `list[T]` | `array` with `items` | Describes element type recursively |
| `list` | `array` with unrestricted `items` | Requires `strict=False` |
| `dict[str, T]` | `object` with typed `additionalProperties` | Requires `strict=False` and describes values recursively |
| `dict` | `object` with unrestricted `additionalProperties` | Requires `strict=False` |
| `Any` | Empty schema (`{}`), allowing any JSON value | Requires `strict=False` |
| `Optional[T]`, `T \| None` | `anyOf` for T and `null` | Also allows null for nullable enums |
| `Union[T, U]`, `T \| U` | `anyOf` | Describes each alternative recursively |
| `Enum` | Primitive type with `enum` | Extracts enum values |
| `Literal["small", "large"]` | `string` with `enum` | All literal values must be strings |

Nullable parameters such as `int | None` accept JSON `null`. Zipcoil lists
annotated parameters as required in the schema even when the Python function
provides a default.

## API Reference

### `@tool` Decorator

Use `@tool`, `@tool()`, or `@tool(strict=True)` for strict mode. Use
`@tool(strict=False)` for non-strict mode. Add `validate=True` to either mode for
[runtime argument validation](#runtime-argument-validation). All forms support
synchronous and asynchronous functions. See [Strict Mode](#strict-mode) for the
tradeoffs and dictionary/list examples.

| Option | Default | Behavior |
| --- | --- | --- |
| `strict` | `True` | Set OpenAI's strict schema flag and check schema compatibility at decoration time. |
| `validate` | `False` | Validate model-supplied arguments locally before tool execution. Does not change the schema or direct Python calls. |

Annotate each parameter. Zipcoil uses the first paragraph of the docstring
as the tool description and the Google-style `Args` section for parameter
descriptions.

```python
from zipcoil import tool


@tool
def get_weather(city: str, unit: str = "celsius") -> str:
    """Get the current weather for a city.

    Args:
        city: The name of the city
        unit: Temperature unit (celsius or fahrenheit)
    """
    return f"The weather in {city} is 22°{unit[0].upper()}"
```

### `Agent` and `AsyncAgent`

The agent is Zipcoil's main abstraction for the tool-calling loop. To create
one, pass a model name (`model`), an OpenAI or Azure OpenAI client (`client`),
and an iterable of functions decorated with `@tool` (`tools`).

Use the same `@tool` decorator for synchronous and asynchronous functions.
`Agent` accepts only synchronous tools and raises `ValueError` if you pass
an async tool when creating it. `AsyncAgent` accepts both, running sync tools
directly and awaiting async tools.

When you call `client.chat.completions.create()` directly, you specify the
model with each request. Zipcoil lets you set `model` once when you create
the agent, as opposed to standard OpenAI usage, to avoid having to specify it every time you call `run`.

| Agent | Client | Tools | `on_tool_result` callback |
| --- | --- | --- | --- |
| `Agent` | `OpenAI` or `AzureOpenAI` | Sync | Sync |
| `AsyncAgent` | `AsyncOpenAI` or `AsyncAzureOpenAI` | Sync or async | Sync or async |

### `Agent.run()` and `AsyncAgent.run()`

Pass the conversation as `messages`. The agent calls the model, executes any
requested tools in order, and sends their results back until the model finishes.
Use `await` with `AsyncAgent.run()` in both modes. Callbacks and collected
results belong to a single run.

| Option | Default | Behavior |
| --- | --- | --- |
| `stream` | `False` | Return an iterator or async iterator of chunks when enabled. |
| `on_tool_result` | `None` | Invoke a callback with one `ToolResultEvent` per completed call, including errors. |
| `no_tool_results` | `False` | Set to `True` to keep the `tool_results` list empty. Callbacks still run. |
| `max_iterations` | `10` | Limit model requests per run. Exhausting the limit raises `RuntimeError`. |

Zipcoil forwards supported Chat Completions options such as `temperature` and
`max_completion_tokens` to the SDK.

| Return type | When | How to use it |
| --- | --- | --- |
| `AgentCompletion` | Either agent, `stream=False` | A [`ChatCompletion`](https://platform.openai.com/docs/api-reference/chat/object) subclass with `.choices`, `.usage`, and `.tool_results`. |
| `AgentStream` | `Agent`, `stream=True` | Iterate with `for`. Call `close()` if you stop early. |
| `AsyncAgentStream` | `AsyncAgent`, `stream=True` | Iterate with `async for`. Use `await stream.aclose()` if you stop early. |

All three expose `tool_results: list[ToolResultEvent]` in call order across
model turns. The list is empty if no tools ran or you passed `no_tool_results=True`.
Completion dumps and `repr` omit the collected events.

### `ToolResult` and `ToolResultEvent`

Return `ToolResult(content=..., data=...)` from a tool to supply application
metadata. Zipcoil sends only `content` to the model.

Tools that return plain values also produce events. Zipcoil uses the value's
string representation as `content` and sets `data` to `None`.

- `content` must be a non-empty string. Invalid content produces an error event.
- `data` defaults to `None`. Supply a JSON object with string keys, JSON-compatible
  nested values, and finite numbers. Zipcoil discards invalid metadata and logs
  a warning identifying the tool and call. Valid content still counts as a success.

| `ToolResultEvent` field | Value |
| --- | --- |
| `tool_call_id` | ID of the model's tool call. |
| `tool_name` | Name of the requested tool. |
| `status` | `"success"` or `"error"`. |
| `content` | The exact text prepared for the model. |
| `data` | Valid metadata from a successful `ToolResult`, otherwise `None`. |

By default, Zipcoil adds each event to `result.tool_results` (or
`stream.tool_results` when streaming) before calling your `on_tool_result`
callback. With `no_tool_results=True`, the callback still runs, but the
list stays empty.

The saved event and the callback each get their own copy of `data`.
For example, if your callback removes a key from `event.data`, the saved
event and the tool's original dictionary still contain that key.

`AsyncAgent` awaits async callbacks before continuing. If a callback raises,
the run stops and the exception reaches the caller. The tool has already run.

## Contributing

Development requires Python 3.11.5+ for Soup Sieve. Zipcoil's runtime requirement remains Python 3.11+.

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
- Pydantic (≥2.8.2, <3)

[CI](https://github.com/vladiliescu/zipcoil/blob/main/.github/workflows/test.yml)
tests Zipcoil on Python 3.11 through 3.14, with separate checks for OpenAI SDK
versions 1.95.1, 2.0.0, 2.54.0, 3.0.0, and the latest eligible release.

## License

Copyright (c) 2025-2026 Vlad Iliescu.

This project is open-source, licensed under the Apache License, Version 2.0 - see the [LICENSE](https://github.com/vladiliescu/zipcoil/blob/main/LICENSE) file for details.

---
