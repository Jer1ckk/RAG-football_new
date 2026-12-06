"""LLM providers behind one interface. Default: a local model through Ollama.

Settings (root .env):
    LLM_PROVIDER=ollama | groq | gemini     (default ollama)
    LLM_MODEL=qwen3:8b                       (provider-specific model name)
    OLLAMA_URL=http://localhost:11434
    GROQ_API_KEY=...   GEMINI_API_KEY=...
"""

import os
import re
from dataclasses import dataclass
from typing import Protocol

import httpx
from dotenv import load_dotenv

from sportsfinder.config import ENV_PATH

DEFAULT_MODELS = {"ollama": "qwen3:8b", "groq": "llama-3.3-70b-versatile", "gemini": "gemini-2.5-flash"}
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMError(RuntimeError):
    """The model could not produce an answer (not running, no key, rate limit, ...)."""


@dataclass(frozen=True)
class Message:
    role: str  # "system" or "user"
    content: str


class LLM(Protocol):
    name: str

    def complete(self, messages: list[Message]) -> str: ...


def _post(url: str, payload: dict, headers: dict | None = None, timeout: float = 120.0) -> dict:
    try:
        response = httpx.post(url, json=payload, headers=headers, timeout=timeout)
    except httpx.HTTPError as error:
        raise LLMError(f"could not reach {url.split('/v1')[0].split('/api')[0]} ({type(error).__name__})") from None
    if response.status_code == 429:
        raise LLMError("rate limit reached; try again in a minute")
    if response.status_code >= 400:
        raise LLMError(f"model server returned {response.status_code}: {response.text[:200]}")
    return response.json()


class OllamaLLM:
    def __init__(self, model: str, url: str = "http://localhost:11434"):
        self.name = f"ollama/{model}"
        self.model = model
        self.url = url.rstrip("/")

    def complete(self, messages: list[Message]) -> str:
        data = _post(f"{self.url}/api/chat", {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "stream": False,
            "think": False,  # qwen3's reasoning mode is slow and not needed for grounded answers
            "options": {"temperature": 0.2},
        })
        if "error" in data:
            raise LLMError(data["error"])
        return THINK_BLOCK.sub("", data["message"]["content"]).strip()


class GroqLLM:
    def __init__(self, model: str, api_key: str):
        self.name = f"groq/{model}"
        self.model = model
        self.api_key = api_key

    def complete(self, messages: list[Message]) -> str:
        data = _post(
            "https://api.groq.com/openai/v1/chat/completions",
            {"model": self.model, "temperature": 0.2,
             "messages": [{"role": m.role, "content": m.content} for m in messages]},
            headers={"Authorization": f"Bearer {self.api_key}"},
        )
        return data["choices"][0]["message"]["content"].strip()


class GeminiLLM:
    def __init__(self, model: str, api_key: str):
        self.name = f"gemini/{model}"
        self.model = model
        self.api_key = api_key

    def complete(self, messages: list[Message]) -> str:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        user = "\n\n".join(m.content for m in messages if m.role != "system")
        data = _post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            {"systemInstruction": {"parts": [{"text": system}]},
             "contents": [{"role": "user", "parts": [{"text": user}]}],
             "generationConfig": {"temperature": 0.2}},
            headers={"x-goog-api-key": self.api_key},
        )
        try:
            return "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]).strip()
        except (KeyError, IndexError):
            raise LLMError("Gemini returned no answer (it may have been blocked)") from None


def llm_from_env() -> LLM:
    load_dotenv(ENV_PATH, interpolate=False)
    provider = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
    if provider not in DEFAULT_MODELS:
        raise LLMError(f"LLM_PROVIDER must be one of {sorted(DEFAULT_MODELS)}, not {provider!r}")
    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS[provider]
    if provider == "ollama":
        return OllamaLLM(model, os.getenv("OLLAMA_URL", "http://localhost:11434"))
    key_name = f"{provider.upper()}_API_KEY"
    key = os.getenv(key_name, "").strip()
    if not key:
        raise LLMError(f"set {key_name} in .env to use {provider}")
    return GroqLLM(model, key) if provider == "groq" else GeminiLLM(model, key)
