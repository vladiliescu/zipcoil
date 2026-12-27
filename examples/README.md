# Zipcoil examples

Set `OPENAI_API_KEY` in your environment and run the scripts from the repository
root with [uv](https://docs.astral.sh/uv/). They use `gpt-4o` by default. Set
`OPENAI_MODEL` to use a different model. For Azure, see how to
[configure the client and deployment name](../README.md#azure-openai).

## Getting started

```bash
uv run examples/typed_tools.py
```

| Example | What you'll see |
| --- | --- |
| [typed_tools.py](typed_tools.py) | Use `Literal` for temperature units and an `Enum` for calculator operations. |
| [async_tools.py](async_tools.py) | Combine an async file read with a synchronous word count. |
| [tool_results.py](tool_results.py) | Look up each task by its ID in `result.tool_results`, even when the model replies with a single confirmation. |
| [streaming.py](streaming.py) | Stream a greenhouse summary, then read the exact statistics from `stream.tool_results` without parsing the reply. |
| [streaming_async.py](streaming_async.py) | Use `on_tool_result` to print each SVG path as soon as the swatch is saved in `generated_swatches/`. |

## OpenAI SDK vs. Zipcoil

Each pair runs the same prompt with and without Zipcoil.

| Example | OpenAI SDK | Zipcoil |
| --- | --- | --- |
| Get a sample temperature for Paris and multiply 15 by 23. | [basic_openai.py](comparisons/basic_openai.py) | [basic_zipcoil.py](comparisons/basic_zipcoil.py) |
| Add two tasks, handle a duplicate, stream the reply and print a link to the new task. | [tasks_openai.py](comparisons/tasks_openai.py) | [tasks_zipcoil.py](comparisons/tasks_zipcoil.py) |

## Applications

The [to-do chatbot](apps/todo_chatbot/) lets you add, list and complete tasks
from the command line. It keeps the list in memory until you quit.

```bash
cd examples/apps/todo_chatbot
uv run app.py
```
