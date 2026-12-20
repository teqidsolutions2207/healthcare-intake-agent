"""Settings, read from environment variables (and a local .env file if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    """Tiny .env loader so the demo needs no extra dependency. Existing env vars win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _get(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "mock"  # mock | anthropic | openai
    anthropic_model: str = "claude-haiku-5-5"
    openai_model: str = "gpt-4.1-mini"
    embeddings_provider: str = "hashing"  # hashing | openai
    openai_embedding_model: str = "text-embedding-3-small"
    database_url: str = ""
    chroma_dir: str = ""
    knowledge_base_dir: str = ""
    audit_log_path: str = ""
    clinic_today: str = ""  # YYYY-MM-DD, pin "today" for tests and demos
    retrieval_top_k: int = 4
    retrieval_min_score: float = 0.12
    extra: dict = field(default_factory=dict)

    @property
    def today(self) -> date:
        return date.fromisoformat(self.clinic_today) if self.clinic_today else date.today()


def get_settings() -> Settings:
    _load_dotenv(PROJECT_ROOT / ".env")
    var_dir = PROJECT_ROOT / "var"
    return Settings(
        llm_provider=_get("LLM_PROVIDER", "mock").lower(),
        anthropic_model=_get("ANTHROPIC_MODEL", "claude-haiku-5-5"),
        openai_model=_get("OPENAI_MODEL", "gpt-4.1-mini"),
        embeddings_provider=_get("EMBEDDINGS_PROVIDER", "hashing").lower(),
        openai_embedding_model=_get("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
        database_url=_get("DATABASE_URL", f"sqlite:///{var_dir / 'clinic.db'}"),
        chroma_dir=_get("CHROMA_DIR", str(var_dir / "chroma")),
        knowledge_base_dir=_get("KNOWLEDGE_BASE_DIR", str(PROJECT_ROOT / "data" / "knowledge_base")),
        audit_log_path=_get("AUDIT_LOG_PATH", str(var_dir / "audit.jsonl")),
        clinic_today=_get("CLINIC_TODAY", ""),
        retrieval_top_k=int(_get("RETRIEVAL_TOP_K", "4")),
        retrieval_min_score=float(_get("RETRIEVAL_MIN_SCORE", "0.12")),
    )
