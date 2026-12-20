from clinic_agent.db import repository as repo


def test_free_slots_by_department_and_date(engine):
    r = repo.list_free_slots(engine, "skin", "2027-01-05")
    assert r["ok"] and r["department"] == "Dermatology"
    assert r["slots"] and all(s["starts_at"].startswith("2027-01-05") for s in r["slots"])


def test_no_slots_on_sunday(engine):
    assert repo.list_free_slots(engine, "General Medicine", "2027-01-10")["slots"] == []


def test_identity_check_hides_whether_patient_exists(engine):
    wrong_dob = repo.get_patient_appointments(engine, "PT-1001", "2000-01-01")
    unknown = repo.get_patient_appointments(engine, "PT-9999", "1990-05-14")
    assert not wrong_dob["ok"] and wrong_dob["error"] == unknown["error"] == repo.VERIFY_FAILED


def test_book_then_cancel_frees_the_slot(engine):
    slot = repo.list_free_slots(engine, "Orthopaedics", "2027-01-06")["slots"][0]["slot_id"]
    booked = repo.book_appointment(engine, "PT-1002", "02/11/1985", slot, "Knee pain")
    assert booked["ok"]
    again = repo.book_appointment(engine, "PT-1003", "1978-03-27", slot, "Back pain")
    assert not again["ok"]  # cannot double-book
    mine = repo.get_patient_appointments(engine, "PT-1002", "1985-11-02")["appointments"]
    assert booked["appointment_id"] in [a["appointment_id"] for a in mine]
    assert repo.cancel_appointment(engine, "PT-1002", "1985-11-02", booked["appointment_id"])["ok"]
    free_ids = [s["slot_id"] for s in repo.list_free_slots(engine, "Orthopaedics", "2027-01-06", 10)["slots"]]
    assert slot in free_ids


def test_cannot_cancel_someone_elses_appointment(engine):
    r = repo.cancel_appointment(engine, "PT-1002", "1985-11-02", "A-501")  # A-501 belongs to PT-1001
    assert not r["ok"]


def test_intake_validates_phone(engine):
    assert not repo.create_intake_record(engine, "Test Person", "12345", "Fever", "general")["ok"]
    ok = repo.create_intake_record(engine, "Test Person", "+91 98765 43210", "Fever", "general")
    assert ok["ok"] and ok["intake_id"] == "IN-0001" and ok["preferred_department"] == "General Medicine"


def test_tool_arguments_cannot_inject_sql(engine):
    r = repo.get_patient_appointments(engine, "PT-1001' OR '1'='1", "1990-05-14")
    assert not r["ok"]
