"""
OpenAI-compatible client for the vLLM Bifrost gateway.

Add your key to .env next to this file:
    BIFROST_VK_APP_PROD=sk-bf-...

Then:
    from openai_client import query_model

    print(query_model("What is Python?"))
"""

import os
import pathlib
from typing import Optional

from openai import OpenAI

ENV_FILE = pathlib.Path(__file__).resolve().parent / ".env"


def load_env() -> None:
    """Load KEY=value lines from .env. Variables already set in the environment win."""
    if not ENV_FILE.exists():
        return
    for line in ENV_FILE.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


load_env()

DEFAULT_BASE_URL = os.getenv("BIFROST_BASE_URL") or "http://10.1.1.35:8080/openai"
DEFAULT_MODEL = "vllm-openai-compatible/qwen3-14b"


def get_virtual_key() -> str:
    key = os.getenv("BIFROST_VK_APP_PROD")
    if not key:
        raise RuntimeError(f"BIFROST_VK_APP_PROD is not set. Add it to {ENV_FILE}")
    return key


def get_client(base_url: str = DEFAULT_BASE_URL, api_key: Optional[str] = None) -> OpenAI:
    return OpenAI(base_url=base_url, api_key=api_key or get_virtual_key())


def _ask(content, model: str, max_tokens: int, base_url: str, api_key: Optional[str]):
    resp = get_client(base_url, api_key).chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens,
    )
    return resp.choices[0].message


def query_model(
    question: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
) -> str:
    """Ask a question and return the answer text."""
    msg = _ask(question, model, max_tokens, base_url, api_key)
    return (msg.content or "").strip()


def query_model_with_reasoning(
    question: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
) -> tuple[str, str]:
    """Return (answer, reasoning). Reasoning is "" if the server doesn't send it."""
    msg = _ask(question, model, max_tokens, base_url, api_key)
    reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None)
    return (msg.content or "").strip(), (reasoning or "").strip()


def query_model_with_vision(
    prompt: str,
    image_url: str,
    model: str = DEFAULT_MODEL,
    max_tokens: int = 512,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
) -> str:
    """Ask about an image (URL or data URI). Needs a multimodal model."""
    content = [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": image_url}},
    ]
    msg = _ask(content, model, max_tokens, base_url, api_key)
    return (msg.content or "").strip()


class ConversationManager:
    """A chat that remembers the previous messages."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        max_tokens: int = 512,
        base_url: str = DEFAULT_BASE_URL,
        api_key: Optional[str] = None,
    ):
        self.model = model
        self.max_tokens = max_tokens
        self.client = get_client(base_url, api_key)
        self.messages = []

    def add_user_message(self, content: str) -> None:
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str) -> None:
        self.messages.append({"role": "assistant", "content": content})

    def query(self, user_input: str) -> str:
        self.add_user_message(user_input)
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=self.messages,
            max_tokens=self.max_tokens,
        )
        content = (resp.choices[0].message.content or "").strip()
        self.add_assistant_message(content)
        return content

    def get_history(self) -> list[dict]:
        return self.messages.copy()

    def clear(self) -> None:
        self.messages = []

    def set_system_prompt(self, system_prompt: str) -> None:
        if self.messages and self.messages[0]["role"] == "system":
            self.messages[0]["content"] = system_prompt
        else:
            self.messages.insert(0, {"role": "system", "content": system_prompt})


if __name__ == "__main__":
    print(query_model("What is the capital of France?"))

    chat = ConversationManager()
    print(chat.query("What is Python?"))
    print(chat.query("What was my first question?"))
