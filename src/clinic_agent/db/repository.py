"""The only code that touches the database. The MCP server exposes these functions as tools.

Design rules:
- Identity check before any patient data: patient ID *and* date of birth must match.
  A failed check says "could not verify" and never reveals whether the patient exists.
- Tools return small dicts with ``ok`` plus data or an ``error``, never raw rows or SQL errors.
- Only parameterised queries (SQLAlchemy Core), so tool arguments cannot inject SQL.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

from sqlalchemy import and_, func, insert, select, update
from sqlalchemy.engine import Engine

from .schema import appointments, doctors, intake_records, patients, slots

VERIFY_FAILED = "Could not verify the patient ID and date of birth. Please check them or call the front desk."


def _parse_date(value: str) -> date | None:
    value = (value or "").strip()
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def _normalise_department(name: str) -> str | None:
    aliases = {
        "general": "General Medicine", "gp": "General Medicine", "general medicine": "General Medicine",
        "paediatrics": "Paediatrics", "pediatrics": "Paediatrics", "children": "Paediatrics", "child": "Paediatrics",
        "dermatology": "Dermatology", "skin": "Dermatology",
        "orthopaedics": "Orthopaedics", "orthopedics": "Orthopaedics", "ortho": "Orthopaedics", "bone": "Orthopaedics",
        "physiotherapy": "Physiotherapy", "physio": "Physiotherapy",
    }
    key = (name or "").strip().lower()
    return aliases.get(key) or next((v for k, v in aliases.items() if k in key), None)


def _verify(conn, patient_id: str, date_of_birth: str) -> bool:
    dob = _parse_date(date_of_birth)
    if not dob or not re.fullmatch(r"PT-\d{4}", (patient_id or "").strip().upper()):
        return False
    row = conn.execute(select(patients.c.patient_id).where(
        and_(patients.c.patient_id == patient_id.strip().upper(), patients.c.date_of_birth == dob))).first()
    return row is not None


def _slot_view(row) -> dict:
    return {
        "slot_id": row.slot_id,
        "starts_at": row.starts_at.strftime("%Y-%m-%d %H:%M"),
        "minutes": row.minutes,
        "doctor": row.full_name,
        "department": row.department,
    }


def list_departments(engine: Engine) -> dict:
    with engine.connect() as conn:
        rows = conn.execute(select(doctors.c.department, func.count()).group_by(doctors.c.department)
                            .order_by(doctors.c.department)).all()
    return {"ok": True, "departments": [{"department": d, "doctors": n} for d, n in rows]}


def list_free_slots(engine: Engine, department: str, on_date: str, limit: int = 5) -> dict:
    dep = _normalise_department(department)
    day = _parse_date(on_date)
    if not dep:
        return {"ok": False, "error": f"Unknown department '{department}'."}
    if not day:
        return {"ok": False, "error": "Please give the date as YYYY-MM-DD."}
    limit = max(1, min(int(limit or 5), 10))
    start = datetime.combine(day, datetime.min.time())
    with engine.connect() as conn:
        rows = conn.execute(
            select(slots.c.slot_id, slots.c.starts_at, slots.c.minutes, doctors.c.full_name, doctors.c.department)
            .join(doctors, doctors.c.doctor_id == slots.c.doctor_id)
            .where(and_(doctors.c.department == dep, slots.c.is_booked.is_(False),
                        slots.c.starts_at >= start, slots.c.starts_at < start + timedelta(days=1)))
            .order_by(slots.c.starts_at).limit(limit)
        ).all()
    return {"ok": True, "department": dep, "date": day.isoformat(), "slots": [_slot_view(r) for r in rows]}


def get_patient_appointments(engine: Engine, patient_id: str, date_of_birth: str) -> dict:
    with engine.connect() as conn:
        if not _verify(conn, patient_id, date_of_birth):
            return {"ok": False, "error": VERIFY_FAILED}
        rows = conn.execute(
            select(appointments.c.appointment_id, appointments.c.reason, slots.c.slot_id, slots.c.starts_at,
                   slots.c.minutes, doctors.c.full_name, doctors.c.department)
            .join(slots, slots.c.slot_id == appointments.c.slot_id)
            .join(doctors, doctors.c.doctor_id == slots.c.doctor_id)
            .where(and_(appointments.c.patient_id == patient_id.strip().upper(), appointments.c.status == "booked"))
            .order_by(slots.c.starts_at)
        ).all()
    return {"ok": True, "patient_id": patient_id.strip().upper(),
            "appointments": [{"appointment_id": r.appointment_id, "reason": r.reason, **_slot_view(r)} for r in rows]}


def book_appointment(engine: Engine, patient_id: str, date_of_birth: str, slot_id: str, reason: str) -> dict:
    reason = (reason or "Consultation").strip()[:200]
    with engine.begin() as conn:
        if not _verify(conn, patient_id, date_of_birth):
            return {"ok": False, "error": VERIFY_FAILED}
        # Claim the slot atomically: only succeeds if it is still free.
        claimed = conn.execute(update(slots).where(and_(slots.c.slot_id == slot_id.strip().upper(),
                                                        slots.c.is_booked.is_(False))).values(is_booked=True))
        if claimed.rowcount != 1:
            return {"ok": False, "error": f"Slot {slot_id} is not available. Please pick another free slot."}
        count = conn.execute(select(func.count()).select_from(appointments)).scalar_one()
        appointment_id = f"A-{501 + count}"
        conn.execute(insert(appointments).values(
            appointment_id=appointment_id, patient_id=patient_id.strip().upper(), slot_id=slot_id.strip().upper(),
            reason=reason, status="booked", created_at=datetime.now()))
        row = conn.execute(
            select(slots.c.slot_id, slots.c.starts_at, slots.c.minutes, doctors.c.full_name, doctors.c.department)
            .join(doctors, doctors.c.doctor_id == slots.c.doctor_id).where(slots.c.slot_id == slot_id.strip().upper())
        ).one()
    return {"ok": True, "appointment_id": appointment_id, **_slot_view(row)}


def cancel_appointment(engine: Engine, patient_id: str, date_of_birth: str, appointment_id: str) -> dict:
    with engine.begin() as conn:
        if not _verify(conn, patient_id, date_of_birth):
            return {"ok": False, "error": VERIFY_FAILED}
        row = conn.execute(select(appointments.c.slot_id).where(and_(
            appointments.c.appointment_id == appointment_id.strip().upper(),
            appointments.c.patient_id == patient_id.strip().upper(),
            appointments.c.status == "booked"))).first()
        if row is None:
            return {"ok": False, "error": f"No active appointment {appointment_id} found for this patient."}
        conn.execute(update(appointments).where(appointments.c.appointment_id == appointment_id.strip().upper())
                     .values(status="cancelled"))
        conn.execute(update(slots).where(slots.c.slot_id == row.slot_id).values(is_booked=False))
    return {"ok": True, "appointment_id": appointment_id.strip().upper(), "status": "cancelled"}


def create_intake_record(engine: Engine, full_name: str, phone: str, reason_for_visit: str,
                         preferred_department: str) -> dict:
    digits = re.sub(r"\D", "", phone or "")[-10:]
    if not (full_name or "").strip():
        return {"ok": False, "error": "Full name is required."}
    if not re.fullmatch(r"[6-9]\d{9}", digits):
        return {"ok": False, "error": "Please give a valid 10-digit mobile number."}
    dep = _normalise_department(preferred_department) or "General Medicine"
    with engine.begin() as conn:
        count = conn.execute(select(func.count()).select_from(intake_records)).scalar_one()
        intake_id = f"IN-{count + 1:04d}"
        conn.execute(insert(intake_records).values(
            intake_id=intake_id, full_name=full_name.strip()[:120], phone=digits,
            reason_for_visit=(reason_for_visit or "Not given").strip()[:300], preferred_department=dep,
            created_at=datetime.now()))
    return {"ok": True, "intake_id": intake_id, "preferred_department": dep,
            "next_step": "The front desk will call back within one working day to confirm the patient ID and first appointment."}
