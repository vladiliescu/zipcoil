# Zipcoil examples

## Getting started

Run the scripts and comparisons from the repository root with [uv](https://docs.astral.sh/uv/).
Copy [`examples/.env.example`](.env.example) to `examples/.env` and fill in `OPENAI_API_KEY`.
The scripts use `gpt-4o` unless you set `OPENAI_MODEL`.

```bash
uv run --env-file examples/.env examples/typed_tools.py
```

Of course, you don't have to use `--env-file examples/.env` if you've already exported the variables.

For [Azure OpenAI](../README.md#azure-openai), put your Azure key, v1 base URL
and deployment name in `examples/.env`:

```dotenv
OPENAI_API_KEY=your-azure-api-key
OPENAI_BASE_URL=https://your-resource.openai.azure.com/openai/v1/
OPENAI_MODEL=your-deployment-name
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
It uses Azure OpenAI and has its own [`.env.example`](apps/todo_chatbot/.env.example).
