## About

We're building Zipcoil, a library for simplifying OpenAI tool usage, helping users build simple AI agents using the OpenAI library.

## Functionality

- When implementing new functionalities, use standard built-in libraries as much as possible. If work can be simplified using an existing external library check with me first. Consider the tradeoffs between writing (lots?) of code while using the builtin libs vs importing a new lib.
- Use type hints for all functions and methods, including return types.
- Test any functionality you create with new pytest unit tests. Remember to run them with uv.
- DO NOT use mocking when writing tests unless absolutely necessary -- test the actual functionality.
- Don't use superflous comments. Use comments to explain why something is done (if not obvious), not what is done.

## Product design

1. Simplicity is a feature. Requiring fewer concepts from developers is itself a competitive advantage.
2. Stay close to the OpenAI SDK. Preserve familiar clients, messages, parameters, completion objects and streaming behavior.
3. Embrace ordinary Python. Functions, decorators, type hints and docstrings should be enough to define tools.
4. Eliminate boilerplate. Zipcoil handles schema generation, tool execution, the conversation loop and common failure scenarios.
5. Keep the scope narrow. The application owns conversation storage, business logic and workflow orchestration.
6. Make simple things simple and advanced things possible. Sensible defaults, optional callbacks, structured results and configurable behavior.
7. Respect the distinction between the model and the application. Developers should have direct access to their tools' results independently of what the model says.
8. Maintain consistency across execution modes. Sync, async, streaming and non-streaming should share the same underlying concepts.

## Engineering

- Prefer the standard library and minimize dependencies.
- Keep implementations small, readable and strongly typed.
- Introduce abstractions only when they solve a concrete problem.
- Let exceptions propagate unless there's a compelling reason to handle them.
- Test actual behavior, avoiding mocks wherever possible.
- Preserve backward compatibility.
- Explain why something exists in documentation and comments.

## The litmus test

Before introducing a new feature, ask: Does this remove more complexity from the developer's application than it introduces through Zipcoil's API?

If the answer is no, then we should seriously reconsider it.

## Build

The application is managed using `uv`, the list of packages is included in `pyproject.toml`. The development libraries can be installed with `uv sync --group dev`.

## Lessons learned
- When adding streaming support, keep API compatibility with OpenAI `chat.completions.create`: `stream=False` returns `ChatCompletion`, and `stream=True` returns an iterable/async-iterable of `ChatCompletionChunk` values.

