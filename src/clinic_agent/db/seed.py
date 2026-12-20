"""Create the tables and fill them with synthetic data. Every person here is made up.

Run:  python -m clinic_agent.db.seed            (wipe and reload)
      python -m clinic_agent.db.seed --if-empty (first run only)
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta

from sqlalchemy import delete, insert
from sqlalchemy.engine import Engine

from ..config import get_settings
from .schema import appointments, doctors, intake_records, make_engine, metadata, patients, slots

PATIENTS = [
    ("PT-1001", "Anjali Raman", date(1990, 5, 14), "9800000001"),
    ("PT-1002", "Karthik Subramanian", date(1985, 11, 2), "9800000002"),
    ("PT-1003", "Meena Joseph", date(1978, 3, 27), "9800000003"),
    ("PT-1004", "Farhan Ali", date(2001, 8, 9), "9800000004"),
    ("PT-1005", "Lakshmi Narayanan", date(1962, 1, 30), "9800000005"),
]

DOCTORS = [
    (1, "Dr. Priya Venkat", "General Medicine"),
    (2, "Dr. Arjun Mehta", "General Medicine"),
    (3, "Dr. Sara Thomas", "Paediatrics"),
    (4, "Dr. Ravi Kumar", "Dermatology"),
    (5, "Dr. Nisha Iyer", "Orthopaedics"),
    (6, "Dr. Imran Khan", "Physiotherapy"),
]

DEPARTMENTS = sorted({d[2] for d in DOCTORS})


def _clinic_times(day: date, minutes: int) -> list[datetime]:
    """Slot start times for one day: 9-13 and 14-19 on weekdays, 9-14 on Saturday, none on Sunday."""
    if day.weekday() == 6:
        return []
    blocks = [(time(9), time(14))] if day.weekday() == 5 else [(time(9), time(13)), (time(14), time(19))]
    out: list[datetime] = []
    for start, end in blocks:
        t = datetime.combine(day, start)
        while t + timedelta(minutes=minutes) <= datetime.combine(day, end):
            out.append(t)
            t += timedelta(minutes=minutes)
    return out


def seed(engine: Engine, today: date, days: int = 14, rng_seed: int = 7) -> None:
    rng = random.Random(rng_seed)
    metadata.create_all(engine)
    with engine.begin() as conn:
        for table in (appointments, intake_records, slots, doctors, patients):
            conn.execute(delete(table))
        conn.execute(insert(patients), [dict(patient_id=p, full_name=n, date_of_birth=d, phone=ph)
                                        for p, n, d, ph in PATIENTS])
        conn.execute(insert(doctors), [dict(doctor_id=i, full_name=n, department=dep) for i, n, dep in DOCTORS])

        slot_rows, n = [], 1000
        for offset in range(days):
            day = today + timedelta(days=offset)
            for doctor_id, _, dep in DOCTORS:
                minutes = 40 if dep == "Physiotherapy" else 20
                for start in _clinic_times(day, minutes):
                    if rng.random() < 0.5:  # each doctor offers about half the day as bookable slots
                        n += 1
                        slot_rows.append(dict(slot_id=f"S-{n}", doctor_id=doctor_id, starts_at=start,
                                              minutes=minutes, is_booked=rng.random() < 0.35))
        conn.execute(insert(slots), slot_rows)

        # A few existing appointments so "show my appointments" has something to find.
        booked = [s for s in slot_rows if s["is_booked"]]
        appt_rows = []
        for i, (patient_id, *_rest) in enumerate(PATIENTS[:3]):
            s = booked[i * 7]
            appt_rows.append(dict(appointment_id=f"A-{501 + i}", patient_id=patient_id, slot_id=s["slot_id"],
                                  reason="Follow-up visit", status="booked",
                                  created_at=datetime.combine(today, time(8))))
        conn.execute(insert(appointments), appt_rows)


def ensure_seeded(engine: Engine, today: date) -> bool:
    """Seed only if the database has no data yet. Returns True if it seeded."""
    from sqlalchemy import inspect, select

    if inspect(engine).has_table("patients"):
        with engine.connect() as conn:
            if conn.execute(select(patients.c.patient_id)).first() is not None:
                return False
    seed(engine, today)
    return True


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Load synthetic clinic data")
    parser.add_argument("--if-empty", action="store_true", help="only seed a database that has no data yet")
    args = parser.parse_args()
    settings = get_settings()
    engine = make_engine(settings.database_url)
    if args.if_empty and not ensure_seeded(engine, settings.today):
        print("Database already has data; left it as it is.")
        return
    if not args.if_empty:
        seed(engine, settings.today)
    print(f"Seeded synthetic clinic data (today = {settings.today}).")


if __name__ == "__main__":
    main()
