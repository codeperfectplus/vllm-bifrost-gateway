# OpenAI client usage

A small client for the vLLM + Bifrost gateway.

## Setup

1. Copy `openai_client.py` into your project and run `pip install openai`.
2. Create a `.env` file next to it:

```bash
BIFROST_VK_APP_PROD=sk-bf-...

# Optional. Defaults to http://10.1.1.35:8080/openai
BIFROST_BASE_URL=http://10.1.1.35:8080/openai
```

Environment variables that are already set take precedence over `.env`.

## Usage

### Ask a question

```python
from openai_client import query_model

print(query_model("What is Python?"))
```

### Chat with history

```python
from openai_client import ConversationManager

chat = ConversationManager()
print(chat.query("What is Python?"))
print(chat.query("Can you give me an example?"))  # remembers the first question
```

### Get the reasoning separately

```python
from openai_client import query_model_with_reasoning

answer, reasoning = query_model_with_reasoning("What is 15 * 23?")
```

`reasoning` is empty unless the server runs vLLM with a reasoning parser.

### Ask about an image

Needs a multimodal model (Qwen3-14B is text-only).

```python
from openai_client import query_model_with_vision

print(query_model_with_vision("Describe this image", "https://example.com/image.jpg"))
```

### Anything else

`get_client()` returns a normal `OpenAI` client, for streaming, tools and so on.

```python
from openai_client import DEFAULT_MODEL, get_client

stream = get_client().chat.completions.create(
    model=DEFAULT_MODEL,
    messages=[{"role": "user", "content": "Write a short poem"}],
    stream=True,
)
for chunk in stream:
    if chunk.choices and chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
```

## Options

All the `query_*` functions and `ConversationManager` accept:

| Option | Default |
|---|---|
| `model` | `vllm-openai-compatible/qwen3-14b` |
| `max_tokens` | `512` |
| `base_url` | `BIFROST_BASE_URL`, else `http://10.1.1.35:8080/openai` |
| `api_key` | `BIFROST_VK_APP_PROD` |

## Troubleshooting

- **`BIFROST_VK_APP_PROD is not set`**: add it to `.env` next to `openai_client.py`.
- **Connection error**: check that you're on the VPN and that `BIFROST_BASE_URL` is right.
- **401 Unauthorized**: the key doesn't match a virtual key in Bifrost.
- **Model not found**: use the `provider/model-id` format, e.g. `vllm-openai-compatible/qwen3-14b`.
