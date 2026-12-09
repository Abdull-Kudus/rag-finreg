import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Local runs read secrets from .env; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


_load_dotenv()

_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")  # "ollama", or "openai" for any OpenAI-compatible API


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv("DATABASE_URL", "postgresql://finrag:finrag@localhost:5433/finrag")
    llm_provider: str = _PROVIDER
    llm_model: str = os.getenv("LLM_MODEL", "gemma2:9b" if _PROVIDER == "ollama" else "llama-3.3-70b-versatile")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_api_key: str = os.getenv("LLM_API_KEY", "")
    judge_model: str = os.getenv("JUDGE_MODEL", "")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://localhost:11434")
    embed_model: str = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
    embed_dim: int = 384
    top_k: int = int(os.getenv("TOP_K", "5"))


settings = Settings()
