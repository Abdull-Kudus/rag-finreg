"""Minimal client for a local Ollama server."""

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
