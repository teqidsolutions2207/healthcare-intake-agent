import asyncio

from clinic_agent.mcp_client import connect
from clinic_agent.mcp_server import build_server

EXPECTED_TOOLS = {"list_departments", "list_free_slots", "get_patient_appointments", "book_appointment",
                  "cancel_appointment", "create_intake_record"}


def test_tools_are_listed_with_schemas(engine):
    async def go():
        async with connect("inprocess", build_server(engine)) as tools:
            return await tools.schemas()
    schemas = asyncio.run(go())
    assert {s["name"] for s in schemas} == EXPECTED_TOOLS
    book = next(s for s in schemas if s["name"] == "book_appointment")
    assert set(book["input_schema"]["required"]) == {"patient_id", "date_of_birth", "slot_id"}


def test_tool_call_round_trip(engine):
    async def go():
        async with connect("inprocess", build_server(engine)) as tools:
            return await tools.call("get_patient_appointments", {"patient_id": "PT-1001", "date_of_birth": "1990-05-14"})
    r = asyncio.run(go())
    assert r["ok"] and r["appointments"][0]["appointment_id"] == "A-501"


def test_stdio_server_starts_and_answers(monkeypatch, settings, engine):
    """Launch the real server as a subprocess over stdio, the way an MCP client would."""
    monkeypatch.setenv("DATABASE_URL", settings.database_url)

    async def go():
        async with connect("stdio") as tools:
            return await tools.call("list_departments", {})
    r = asyncio.run(go())
    assert r["ok"] and len(r["departments"]) == 5
