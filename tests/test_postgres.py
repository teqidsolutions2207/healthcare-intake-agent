"""Runs the database tools against a real Postgres (the docker-compose setup).
Skipped unless TEST_DATABASE_URL is set, e.g.
    TEST_DATABASE_URL=postgresql+psycopg://clinic:clinic@localhost:5432/clinic pytest tests/test_postgres.py
"""

import os
from datetime import date

import pytest

from clinic_agent.db import repository as repo
from clinic_agent.db.schema import make_engine
from clinic_agent.db.seed import seed

URL = os.environ.get("TEST_DATABASE_URL")
pytestmark = pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set")


def test_tools_on_postgres():
    engine = make_engine(URL)
    seed(engine, date(2027, 1, 4))
    slots = repo.list_free_slots(engine, "General Medicine", "2027-01-05")["slots"]
    assert slots
    booked = repo.book_appointment(engine, "PT-1004", "2001-08-09", slots[0]["slot_id"], "Check-up")
    assert booked["ok"]
    assert repo.get_patient_appointments(engine, "PT-1004", "2001-08-09")["appointments"]
    assert repo.cancel_appointment(engine, "PT-1004", "2001-08-09", booked["appointment_id"])["ok"]
    assert repo.create_intake_record(engine, "Test Person", "9876543210", "Fever", "general")["ok"]
