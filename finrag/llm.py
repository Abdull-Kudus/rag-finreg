"""LLM clients: a local Ollama server, or any OpenAI-compatible API (Groq, OpenAI, ...)."""

import time
from typing import Protocol

import httpx

from finrag.config import settings


class LLM(Protocol):
    def chat(self, system: str, user: str) -> str: ...


class OllamaLLM:
    def __init__(self, model: str | None = None, url: str | None = None, num_ctx: int = 4096):
        self.model = model or settings.llm_model
        self.url = (url or settings.ollama_url).rstrip("/")
        self.num_ctx = num_ctx

    def chat(self, system: str, user: str) -> str:
        resp = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model,
                "stream": False,
                "options": {"temperature": 0, "num_ctx": self.num_ctx},
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=900,
        )
        resp.raise_for_status()
        return resp.json()["message"]["content"].strip()


class OpenAICompatibleLLM:
    """Chat Completions over HTTP; retries rate limits using the server's Retry-After."""

    def __init__(self, model: str, base_url: str, api_key: str, max_retries: int = 4):
        if not api_key:
            raise RuntimeError("LLM_API_KEY is not set")
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.max_retries = max_retries

    def chat(self, system: str, user: str) -> str:
        body = {
            "model": self.model,
            "temperature": 0,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        for attempt in range(self.max_retries + 1):
            resp = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self.headers, timeout=120)
            if resp.status_code != 429 or attempt == self.max_retries:
                break
            time.sleep(min(float(resp.headers.get("retry-after", 2 ** attempt)), 60))
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


def make_llm(model: str | None = None) -> LLM:
    if settings.llm_provider == "ollama":
        return OllamaLLM(model=model)
    return OpenAICompatibleLLM(model or settings.llm_model, settings.llm_base_url, settings.llm_api_key)
