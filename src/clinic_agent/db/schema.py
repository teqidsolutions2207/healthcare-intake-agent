"""Tables, defined once with SQLAlchemy Core so the same code runs on SQLite and Postgres."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import (
    Boolean, Column, Date, DateTime, ForeignKey, Integer, MetaData, String, Table, Text, create_engine,
)
from sqlalchemy.engine import Engine

metadata = MetaData()

patients = Table(
    "patients", metadata,
    Column("patient_id", String(16), primary_key=True),  # e.g. PT-1001
    Column("full_name", String(120), nullable=False),
    Column("date_of_birth", Date, nullable=False),
    Column("phone", String(20), nullable=False),
)

doctors = Table(
    "doctors", metadata,
    Column("doctor_id", Integer, primary_key=True),
    Column("full_name", String(120), nullable=False),
    Column("department", String(40), nullable=False),
)

slots = Table(
    "slots", metadata,
    Column("slot_id", String(16), primary_key=True),  # e.g. S-1042
    Column("doctor_id", Integer, ForeignKey("doctors.doctor_id"), nullable=False),
    Column("starts_at", DateTime, nullable=False),
    Column("minutes", Integer, nullable=False),
    Column("is_booked", Boolean, nullable=False, default=False),
)

appointments = Table(
    "appointments", metadata,
    Column("appointment_id", String(16), primary_key=True),  # e.g. A-501
    Column("patient_id", String(16), ForeignKey("patients.patient_id"), nullable=False),
    Column("slot_id", String(16), ForeignKey("slots.slot_id"), nullable=False),
    Column("reason", Text, nullable=False),
    Column("status", String(16), nullable=False, default="booked"),  # booked | cancelled
    Column("created_at", DateTime, nullable=False),
)

intake_records = Table(
    "intake_records", metadata,
    Column("intake_id", String(16), primary_key=True),  # e.g. IN-0001
    Column("full_name", String(120), nullable=False),
    Column("phone", String(20), nullable=False),
    Column("reason_for_visit", Text, nullable=False),
    Column("preferred_department", String(40), nullable=False),
    Column("created_at", DateTime, nullable=False),
)


def make_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite:///"):
        Path(database_url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
    return create_engine(database_url, future=True)
