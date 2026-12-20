"""The language model that writes answers: a local model running in Ollama.

Settings (root .env):
    LLM_MODEL=qwen3:8b
    OLLAMA_URL=http://localhost:11434
"""

import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import httpx
from dotenv import load_dotenv

from sportsfinder.config import ENV_PATH

DEFAULT_MODEL = "qwen3:8b"
DEFAULT_URL = "http://localhost:11434"
# Some models leak their reasoning even when told not to think, sometimes without the opening tag.
THINK_BLOCK = re.compile(r"\A.*?</think>", re.DOTALL)
CONTEXT_TOKENS = 8192  # 8 passages take about 3,600 tokens; Ollama's default of 4,096 could cut some off


class LLMError(RuntimeError):
    """The model could not produce an answer (not running, model not pulled, ...)."""


@dataclass(frozen=True)
class Message:
    role: str  # "system" or "user"
    content: str


class LLM(Protocol):
    name: str

    def complete(self, messages: list[Message]) -> str: ...


def _post(url: str, payload: dict, timeout: float = 120.0) -> dict:
    try:
        response = httpx.post(url, json=payload, timeout=timeout)
    except httpx.HTTPError as error:
        raise LLMError(f"could not reach {url.split('/api')[0]} ({type(error).__name__})") from None
    if response.status_code == 429:
        raise LLMError("rate limit reached; try again in a minute")
    if response.status_code >= 400:
        raise LLMError(f"model server returned {response.status_code}: {response.text[:200]}")
    return response.json()


class OllamaLLM:
    def __init__(self, model: str, url: str = DEFAULT_URL):
        self.name = f"ollama/{model}"
        self.model = model
        self.url = url.rstrip("/")

    def _payload(self, messages: list[Message], stream: bool) -> dict:
        return {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": stream,
            "think": False,  # qwen3's reasoning mode is slow and not needed for grounded answers
            "options": {"temperature": 0.2, "num_ctx": CONTEXT_TOKENS},
        }

    def stream(self, messages: list[Message]) -> Iterator[str]:
        """The answer in pieces, as the model writes it."""
        try:
            with httpx.stream("POST", f"{self.url}/api/chat", json=self._payload(messages, True), timeout=120.0) as response:
                if response.status_code >= 400:
                    raise LLMError(f"the model returned HTTP {response.status_code}: {response.read().decode(errors='replace')[:200]}")
                for line in response.iter_lines():
                    if not line.strip():
                        continue
                    data = json.loads(line)
                    if "error" in data:
                        raise LLMError(data["error"])
                    if text := data.get("message", {}).get("content"):
                        yield text
        except httpx.HTTPError as error:
            raise LLMError(f"could not reach {self.url} ({type(error).__name__})") from None

    def complete(self, messages: list[Message]) -> str:
        data = _post(f"{self.url}/api/chat", self._payload(messages, False))
        if "error" in data:
            raise LLMError(data["error"])
        return THINK_BLOCK.sub("", data["message"]["content"]).strip()


def llm_from_env() -> LLM:
    load_dotenv(ENV_PATH, interpolate=False)
    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODEL
    return OllamaLLM(model, os.getenv("OLLAMA_URL", "").strip() or DEFAULT_URL)
