"""MCP server: exposes the clinic database as tools any MCP client (this agent, Claude Desktop,
an IDE) can call.

Run over stdio (how the agent launches it):   python -m clinic_agent.mcp_server
Run over HTTP:                                  python -m clinic_agent.mcp_server --http --port 8000
"""

from __future__ import annotations

import argparse

from mcp.server.mcpserver import MCPServer
from sqlalchemy.engine import Engine

from .config import get_settings
from .db import repository as repo
from .db.schema import make_engine
from .db.seed import ensure_seeded


def build_server(engine: Engine | None = None) -> MCPServer:
    engine = engine or make_engine(get_settings().database_url)
    server = MCPServer(
        "clinic-front-desk",
        instructions="Tools for Neem Tree Family Clinic (fictional): departments, free slots, "
                     "appointments and new-patient intake. Patient tools need patient ID + date of birth.",
    )

    @server.tool()
    def list_departments() -> dict:
        """List the clinic's departments and how many doctors each has."""
        return repo.list_departments(engine)

    @server.tool()
    def list_free_slots(department: str, date: str, limit: int = 5) -> dict:
        """List free appointment slots for a department on a date (YYYY-MM-DD).
        Departments: General Medicine, Paediatrics, Dermatology, Orthopaedics, Physiotherapy."""
        return repo.list_free_slots(engine, department, date, limit)

    @server.tool()
    def get_patient_appointments(patient_id: str, date_of_birth: str) -> dict:
        """Show a patient's upcoming appointments. Needs patient ID (e.g. PT-1001) and date of birth."""
        return repo.get_patient_appointments(engine, patient_id, date_of_birth)

    @server.tool()
    def book_appointment(patient_id: str, date_of_birth: str, slot_id: str, reason: str = "Consultation") -> dict:
        """Book a free slot (e.g. S-1042) for a verified patient. Needs patient ID and date of birth."""
        return repo.book_appointment(engine, patient_id, date_of_birth, slot_id, reason)

    @server.tool()
    def cancel_appointment(patient_id: str, date_of_birth: str, appointment_id: str) -> dict:
        """Cancel a patient's appointment (e.g. A-501). Needs patient ID and date of birth."""
        return repo.cancel_appointment(engine, patient_id, date_of_birth, appointment_id)

    @server.tool()
    def create_intake_record(full_name: str, phone: str, reason_for_visit: str,
                             preferred_department: str = "General Medicine") -> dict:
        """Register a new patient's intake details so the front desk can call back and create a patient ID."""
        return repo.create_intake_record(engine, full_name, phone, reason_for_visit, preferred_department)

    return server


def main() -> None:
    parser = argparse.ArgumentParser(description="Clinic front-desk MCP server")
    parser.add_argument("--http", action="store_true", help="serve over streamable HTTP instead of stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    settings = get_settings()
    engine = make_engine(settings.database_url)
    ensure_seeded(engine, settings.today)  # first run on an empty database
    server = build_server(engine)
    if args.http:
        server.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        server.run()


if __name__ == "__main__":
    main()
