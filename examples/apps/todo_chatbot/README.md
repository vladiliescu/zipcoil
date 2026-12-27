# To-do chatbot

Ask the chatbot to add, list or complete tasks. It remembers the conversation
and your to-do list until you quit.

## Run

You'll need [uv](https://docs.astral.sh/uv/), Python 3.11 or newer and an Azure
OpenAI deployment that supports Chat Completions and tool calling.

```bash
cd examples/apps/todo_chatbot
cp -n .env.example .env
```

Fill in your API key and deployment name in `.env`. Set `AZURE_OPENAI_ENDPOINT`
to the full v1 base URL, e.g. `https://your-resource.openai.azure.com/openai/v1/`.
Then run:

```bash
uv run --env-file .env app.py
```

If you already exported the three variables, run `uv run app.py` instead.

Example exchange (replies may vary):

```text
You: Add buy milk and call Sam.
Assistant: Added 1: buy milk and 2: call Sam.
You: Mark the first one done.
Assistant: Completed task 1: buy milk.
You: What's on my list?
Assistant: 1. [x] buy milk
2. [ ] call Sam
You: quit
```

Type `quit` or send EOF (`Ctrl-D` on macOS/Linux) to exit.
