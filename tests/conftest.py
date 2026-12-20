import asyncio
from pathlib import Path

import pytest

from clinic_agent.config import PROJECT_ROOT, Settings
from clinic_agent.db.schema import make_engine
from clinic_agent.db.seed import seed
from clinic_agent.graph import build_agent
from clinic_agent.mcp_server import build_server

TODAY = "2027-01-04"  # a Monday, so "tomorrow" is a working day


@pytest.fixture()
def settings(tmp_path: Path) -> Settings:
    return Settings(
        llm_provider="mock",
        embeddings_provider="hashing",
        database_url=f"sqlite:///{tmp_path / 'clinic.db'}",
        chroma_dir="",  # in-memory Chroma
        knowledge_base_dir=str(PROJECT_ROOT / "data" / "knowledge_base"),
        audit_log_path=str(tmp_path / "audit.jsonl"),
        clinic_today=TODAY,
    )


@pytest.fixture()
def engine(settings):
    eng = make_engine(settings.database_url)
    seed(eng, settings.today)
    return eng


def ask_many(settings, engine, questions, llm=None):
    """Run questions through the full agent (in-process MCP server on the test database)."""
    async def go():
        async with build_agent(settings, mcp_mode="inprocess", server=build_server(engine), llm=llm) as agent:
            return [await agent.ask(q) for q in questions]
    return asyncio.run(go())
