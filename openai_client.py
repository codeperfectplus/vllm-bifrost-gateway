"""
OpenAI-compatible client for vLLM Bifrost Gateway.

Usage:
    from openai_client import query_model, get_client

    # Simple usage
    response = query_model("What is Python?")
    print(response)

    # Advanced usage with custom client
    client = get_client(base_url="http://localhost:8080/openai", api_key="your-key")
    response = client.chat.completions.create(
        model="vllm-openai-compatible/qwen3-14b",
        messages=[{"role": "user", "content": "Hello"}],
        max_tokens=512
    )
    print(response.choices[0].message.content)
"""

import json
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


def get_virtual_key() -> str:
    """Return the Bifrost virtual key from the environment or .env."""
    load_env()
    key = os.environ.get("BIFROST_VIRTUAL_KEY")
    if not key:
        raise RuntimeError(f"BIFROST_VIRTUAL_KEY is not set. Add it to {ENV_FILE}")
    return key


DEFAULT_BASE_URL = os.getenv("BIFROST_BASE_URL", "http://10.1.1.35:8080/openai")


class BifrostConfig:
    """Configuration for Bifrost gateway connection."""

    def __init__(
        self,
        base_url: str = DEFAULT_BASE_URL,
        api_key: Optional[str] = None,
        config_path: Optional[pathlib.Path] = None,
        provider: str = "vllm-openai-compatible",
        model_id: str = "qwen3-14b",
    ):
        """
        Initialize Bifrost configuration.

        Args:
            base_url: Bifrost gateway OpenAI endpoint URL
            api_key: Virtual key. If not provided, read from BIFROST_VIRTUAL_KEY in .env
            config_path: Path to bifrost config.json (used to extract virtual key)
            provider: Model provider prefix (default: vllm-openai-compatible)
            model_id: Model identifier (default: qwen3-14b)
        """
        self.base_url = base_url
        self.provider = provider
        self.model_id = model_id
        self.config_path = config_path or pathlib.Path(__file__).parent / "bifrost" / "config.json"
        self.api_key = api_key or get_virtual_key()

    @property
    def model(self) -> str:
        """Return full model identifier in provider/model format."""
        return f"{self.provider}/{self.model_id}"

def get_client(
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    config_path: Optional[pathlib.Path] = None,
) -> OpenAI:
    """
    Create an OpenAI client configured for Bifrost gateway.

    Args:
        base_url: Bifrost gateway OpenAI endpoint URL
        api_key: Virtual key. If not provided, read from BIFROST_VIRTUAL_KEY in .env
        config_path: Path to bifrost config.json

    Returns:
        Configured OpenAI client instance

    Example:
        client = get_client()
        response = client.chat.completions.create(
            model="vllm-openai-compatible/qwen3-14b",
            messages=[{"role": "user", "content": "Hello"}]
        )
    """
    config = BifrostConfig(
        base_url=base_url,
        api_key=api_key,
        config_path=config_path,
    )

    return OpenAI(
        base_url=config.base_url,
        api_key=config.api_key,
    )


def query_model(
    question: str,
    model: str = "vllm-openai-compatible/qwen3-14b",
    max_tokens: int = 512,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    config_path: Optional[pathlib.Path] = None,
) -> str:
    """
    Simple query function for the OpenAI-compatible endpoint.

    Args:
        question: The prompt/question to send
        model: Model identifier (default: vllm-openai-compatible/qwen3-14b)
        max_tokens: Maximum tokens in response (default: 512)
        base_url: Bifrost gateway URL
        api_key: API key or virtual key
        config_path: Path to bifrost config.json

    Returns:
        Model response text

    Example:
        response = query_model("What is 2+2?")
        print(response)  # "2 + 2 equals 4"
    """
    client = get_client(base_url=base_url, api_key=api_key, config_path=config_path)

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
        max_tokens=max_tokens,
    )

    return (resp.choices[0].message.content or "").strip()


def query_model_with_reasoning(
    question: str,
    model: str = "vllm-openai-compatible/qwen3-14b",
    max_tokens: int = 512,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    config_path: Optional[pathlib.Path] = None,
) -> tuple[str, str]:
    """
    Query model and extract both answer and reasoning (if available).

    Args:
        question: The prompt/question to send
        model: Model identifier
        max_tokens: Maximum tokens in response
        base_url: Bifrost gateway URL
        api_key: API key or virtual key
        config_path: Path to bifrost config.json

    Returns:
        Tuple of (answer, reasoning). Reasoning may be empty string if not available.

    Example:
        answer, reasoning = query_model_with_reasoning("Explain quantum computing")
        print(f"Answer: {answer}")
        print(f"Reasoning: {reasoning}")
    """
    client = get_client(base_url=base_url, api_key=api_key, config_path=config_path)

    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
        max_tokens=max_tokens,
    )

    msg = resp.choices[0].message
    reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", "")
    answer = (msg.content or "").strip()

    return answer, (reasoning or "").strip()


def query_model_with_vision(
    prompt: str,
    image_url: str,
    model: str = "vllm-openai-compatible/qwen3-14b",
    max_tokens: int = 512,
    base_url: str = DEFAULT_BASE_URL,
    api_key: Optional[str] = None,
    config_path: Optional[pathlib.Path] = None,
) -> str:
    """
    Query vision model with text and image.

    Args:
        prompt: Text prompt for the image
        image_url: URL or data URI of the image
        model: Model identifier (must be multimodal)
        max_tokens: Maximum tokens in response
        base_url: Bifrost gateway URL
        api_key: API key or virtual key
        config_path: Path to bifrost config.json

    Returns:
        Model response text

    Example:
        response = query_model_with_vision(
            "Describe this image",
            "https://example.com/image.jpg"
        )
        print(response)
    """
    client = get_client(base_url=base_url, api_key=api_key, config_path=config_path)

    resp = client.chat.completions.create(
        model=model,
        max_tokens=max_tokens,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": image_url}},
                ],
            }
        ],
    )

    return (resp.choices[0].message.content or "").strip()


class ConversationManager:
    """Manage multi-turn conversations with context history."""

    def __init__(
        self,
        model: str = "vllm-openai-compatible/qwen3-14b",
        max_tokens: int = 512,
        base_url: str = DEFAULT_BASE_URL,
        api_key: Optional[str] = None,
        config_path: Optional[pathlib.Path] = None,
    ):
        """
        Initialize conversation manager.

        Args:
            model: Model identifier
            max_tokens: Max tokens per response
            base_url: Bifrost gateway URL
            api_key: API key or virtual key
            config_path: Path to bifrost config.json
        """
        self.model = model
        self.max_tokens = max_tokens
        self.base_url = base_url
        self.api_key = api_key
        self.config_path = config_path
        self.messages = []
        self.client = get_client(
            base_url=base_url,
            api_key=api_key,
            config_path=config_path,
        )

    def add_user_message(self, content: str) -> None:
        """Add user message to conversation history."""
        self.messages.append({"role": "user", "content": content})

    def add_assistant_message(self, content: str) -> None:
        """Add assistant message to conversation history."""
        self.messages.append({"role": "assistant", "content": content})

    def query(self, user_input: str) -> str:
        """
        Send a message and get a response, maintaining context.

        Args:
            user_input: User message to send

        Returns:
            Assistant response

        Example:
            conv = ConversationManager(api_key="your-key")
            answer1 = conv.query("What is Python?")
            answer2 = conv.query("Can you explain more?")  # Has context of first question
        """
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
        """Get the full conversation history."""
        return self.messages.copy()

    def clear(self) -> None:
        """Clear conversation history."""
        self.messages = []

    def set_system_prompt(self, system_prompt: str) -> None:
        """Set system prompt at the beginning of conversation."""
        if self.messages and self.messages[0]["role"] == "system":
            self.messages[0]["content"] = system_prompt
        else:
            self.messages.insert(0, {"role": "system", "content": system_prompt})


if __name__ == "__main__":
    # Example usage
    print("=== Simple Query (No Context) ===")
    answer = query_model("What is the capital of France?")
    print(f"Answer: {answer}\n")

    print("=== Continued Chat (With Context) ===")
    conv = ConversationManager()

    # First question
    q1 = "What is Python?"
    print(f"User: {q1}")
    a1 = conv.query(q1)
    print(f"Assistant: {a1}\n")

    # Follow-up question (model remembers context)
    q2 = "Can you give me a simple example?"
    print(f"User: {q2}")
    a2 = conv.query(q2)
    print(f"Assistant: {a2}\n")

    # Another follow-up
    q3 = "What was my first question?"
    print(f"User: {q3}")
    a3 = conv.query(q3)
    print(f"Assistant: {a3}\n")

    print("=== Conversation History ===")
    for msg in conv.get_history():
        print(f"{msg['role'].upper()}: {msg['content'][:100]}...")

