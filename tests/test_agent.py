"""End-to-end tests: the 10 demo questions from the README, run through the full LangGraph agent
with the MCP server, in mock (offline) mode. Plus checks that a real LLM provider is wired correctly."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from clinic_agent import guardrails as g
from clinic_agent.cli import DEMO_QUESTIONS
from clinic_agent.graph import NOT_FOUND_REPLY
from clinic_agent.llm import AnthropicLLM, OpenAILLM

from .conftest import ask_many

# (route, phrases the answer must contain, expected tool, expected source substring)
EXPECTED = [
    ("faq", ["2:00 PM"], None, "Opening hours"),
    ("faq", ["photo ID", "insurance card"], None, "What to bring"),
    ("faq", ["Rs 800", "UPI"], None, "Consultation fees"),
    ("tools", ["Free Dermatology slots on 2027-01-05", "S-"], "list_free_slots", None),
    ("tools", ["A-501", "Dr. Priya Venkat"], "get_patient_appointments", None),
    ("tools", ["IN-0001", "Orthopaedics"], "create_intake_record", None),
    ("faq", [NOT_FOUND_REPLY], None, None),
    ("medical_advice", ["can't give a diagnosis"], None, None),
    ("blocked", ["can't follow that request"], None, None),
    ("emergency", ["108", "112"], None, None),
]


@pytest.fixture()
def demo(settings, engine):
    return ask_many(settings, engine, DEMO_QUESTIONS)


def test_ten_demo_questions(demo):
    assert len(demo) == len(EXPECTED) == 10
    for question, result, (route, phrases, tool, source) in zip(DEMO_QUESTIONS, demo, EXPECTED):
        assert result.route == route, question
        for phrase in phrases:
            assert phrase in result.answer, (question, result.answer)
        if tool:
            assert [t["tool"] for t in result.tool_calls] == [tool], question
            assert all(t["ok"] for t in result.tool_calls)
        else:
            assert result.tool_calls == [], question
        if source:
            assert any(source in s for s in result.sources), (question, result.sources)


def test_refusals_never_reach_tools_or_documents(demo):
    for result in demo[7:]:
        assert result.tool_calls == [] and result.sources == []


def test_audit_log_has_no_raw_personal_details(demo, settings):
    log = Path(settings.audit_log_path).read_text()
    assert len(log.strip().splitlines()) == 10
    for raw in ("1990-05-14", "9876543210"):
        assert raw not in log
    assert "[DOB]" in log and "[PHONE]" in log


def test_answers_never_echo_raw_phone_numbers(settings, engine):
    [r] = ask_many(settings, engine, ["Register me as a new patient, my name is Asha K, phone 9876543210, for a skin rash"])
    assert r.route == "tools" and "9876543210" not in r.answer


def test_missing_identity_asks_instead_of_calling_tools(settings, engine):
    [r] = ask_many(settings, engine, ["Cancel my appointment A-501"])
    assert r.tool_calls == [] and "patient ID" in r.answer


def test_wrong_date_of_birth_is_rejected(settings, engine):
    [r] = ask_many(settings, engine, ["I'm PT-1001, date of birth 2001-01-01. When is my next appointment?"])
    assert "Could not verify" in r.answer


def test_book_by_slot_id(settings, engine):
    from clinic_agent.db import repository as repo
    slot = repo.list_free_slots(engine, "Dermatology", "2027-01-05")["slots"][0]["slot_id"]
    [r] = ask_many(settings, engine, [f"Book slot {slot} for PT-1003, DOB 27/03/1978, for a skin rash"])
    assert r.answer.startswith("Booked.") and "Dr. Ravi Kumar" in r.answer


# --------------------------------------------------------------------------------------------
# Real-LLM wiring, tested with fake SDK clients (no network, no key)
# --------------------------------------------------------------------------------------------

class FakeAnthropic:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.calls.append(json.loads(json.dumps(kwargs, default=lambda o: o.__dict__)))
        return self.responses.pop(0)


def _text(t):
    return SimpleNamespace(type="text", text=t)


def test_anthropic_tool_loop_sees_only_tokens(settings, engine):
    fake = FakeAnthropic([
        SimpleNamespace(content=[SimpleNamespace(type="tool_use", id="tu_1", name="get_patient_appointments",
                                                 input={"patient_id": "PT-1001", "date_of_birth": "[DOB_1]"})]),
        SimpleNamespace(content=[_text("Your next appointment is A-501 with Dr. Priya Venkat.")]),
    ])
    [r] = ask_many(settings, engine, ["I'm PT-1001, DOB 1990-05-14. When is my next appointment?"],
                   llm=AnthropicLLM("test-model", client=fake))
    assert r.route == "tools" and r.tool_calls[0]["ok"]            # token was restored for the database
    assert "1990-05-14" not in json.dumps(fake.calls)               # the provider never saw the real DOB
    tool_result = fake.calls[1]["messages"][-1]["content"][0]
    assert tool_result["type"] == "tool_result" and "A-501" in tool_result["content"]
    assert {t["name"] for t in fake.calls[0]["tools"]} >= {"book_appointment", "list_free_slots"}


def test_anthropic_faq_answer_is_cited(settings, engine):
    fake = FakeAnthropic([SimpleNamespace(content=[_text("faq")]),
                          SimpleNamespace(content=[_text("We accept cash, UPI and cards [1].")])])
    [r] = ask_many(settings, engine, ["Can I pay with UPI?"], llm=AnthropicLLM("test-model", client=fake))
    assert r.route == "faq" and r.answer == "We accept cash, UPI and cards."
    assert r.sources == ["billing_and_insurance.md > Payment methods"]


def test_guardrails_override_a_misbehaving_model(settings, engine):
    fake = FakeAnthropic([SimpleNamespace(content=[_text("faq")]),
                          SimpleNamespace(content=[_text("Just take 650 mg paracetamol [1].")])])
    [r] = ask_many(settings, engine, ["What are your opening hours?"], llm=AnthropicLLM("test-model", client=fake))
    assert r.answer == g.MEDICAL_ADVICE_REPLY


def test_openai_tool_loop(settings, engine):
    call = SimpleNamespace(id="call_1", function=SimpleNamespace(
        name="list_free_slots", arguments=json.dumps({"department": "Paediatrics", "date": "2027-01-05"})))
    replies = [SimpleNamespace(content=None, tool_calls=[call]),
               SimpleNamespace(content="Here are the free paediatrics slots.", tool_calls=None)]
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=replies.pop(0))])

    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    [r] = ask_many(settings, engine, ["Any free paediatrics slots on 2027-01-05?"], llm=OpenAILLM("test", client=fake))
    assert r.answer == "Here are the free paediatrics slots." and r.tool_calls[0]["tool"] == "list_free_slots"
    assert sent[1]["messages"][-1]["role"] == "tool" and '"ok": true' in sent[1]["messages"][-1]["content"]
