"""LLM providers behind one small interface.

- ``MockLLM``      offline and deterministic: extractive answers and a rule-based tool planner.
                   Lets the whole agent, MCP server and tests run with no API key.
- ``AnthropicLLM`` Claude via the Anthropic Messages API, with native tool use.
- ``OpenAILLM``    OpenAI Chat Completions with function calling.

Every provider gets the same redacted text (personal details are tokens) and the same tools.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any, Awaitable, Callable, Protocol

from .prompts import FAQ_SYSTEM, ROUTER_SYSTEM, TOOLS_SYSTEM
from .rag.embeddings import tokenize
from .rag.store import Chunk

ToolCaller = Callable[[str, dict], Awaitable[dict]]


class LLM(Protocol):
    name: str

    def classify(self, text: str) -> str: ...

    def answer_from_context(self, question: str, chunks: list[Chunk]) -> str: ...

    async def run_tools(self, text: str, tools: list[dict], call_tool: ToolCaller, today: date) -> str: ...


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{i}] ({c.citation})\n{c.text}" for i, c in enumerate(chunks, start=1))


# ======================================================================================
# Mock (offline) provider
# ======================================================================================

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_DEPARTMENT_WORDS = {
    "General Medicine": ["general medicine", "general physician", "gp", "general"],
    "Paediatrics": ["paediatric", "pediatric", "child", "kid", "baby"],
    "Dermatology": ["dermatolog", "skin"],
    "Orthopaedics": ["orthopaedic", "orthopedic", "ortho", "bone", "joint"],
    "Physiotherapy": ["physio"],
}


def find_department(text: str) -> str | None:
    low = text.lower()
    for dep, words in _DEPARTMENT_WORDS.items():
        if any(re.search(rf"\b{re.escape(w)}", low) for w in words):
            return dep
    return None


def find_date(text: str, today: date) -> date | None:
    low = text.lower()
    if m := re.search(r"\b(\d{4}-\d{2}-\d{2})\b", low):
        try:
            return date.fromisoformat(m.group(1))
        except ValueError:
            return None
    if "day after tomorrow" in low:
        return today + timedelta(days=2)
    if "tomorrow" in low:
        return today + timedelta(days=1)
    if "today" in low:
        return today
    for i, name in enumerate(_WEEKDAYS):
        if re.search(rf"\b{name}\b", low):
            ahead = (i - today.weekday()) % 7 or 7
            return today + timedelta(days=ahead)
    return None


def _fmt_time(starts_at: str) -> str:
    hh, mm = starts_at[11:16].split(":")
    h = int(hh)
    return f"{(h - 1) % 12 + 1}:{mm} {'AM' if h < 12 else 'PM'}"


class MockLLM:
    """Deterministic stand-in for an LLM so the agent runs offline."""

    name = "mock"

    def classify(self, text: str) -> str:
        return "tools" if wants_tools(text) else "faq"

    def answer_from_context(self, question: str, chunks: list[Chunk]) -> str:
        """Extractive answer: the sentences that best match the question, from the top one or two
        documents, each cited by its number (the real LLM writes its own wording instead)."""
        q_tokens = set(tokenize(question))
        parts: list[str] = []
        covered: set[str] = set()
        for n, chunk in enumerate(chunks[:2], start=1):
            sentences = re.split(r"(?<=[.!?])\s+", chunk.text)
            scored = [(len(q_tokens & set(tokenize(s))), i, s) for i, s in enumerate(sentences)]
            hits = sorted((t for t in scored if t[0] > 0), key=lambda t: (-t[0], t[1]))[:3]
            chunk_words = set(tokenize(f"{chunk.section} {chunk.text}")) & q_tokens
            if n > 1 and not (set().union(*(set(tokenize(s)) for _, _, s in hits)) & q_tokens) - covered:
                break  # the second document adds nothing the first didn't already cover
            if not hits:
                hits = scored[:2]
            covered |= chunk_words
            parts.append(" ".join(s for _, _, s in sorted(hits, key=lambda t: t[1])) + f" [{n}]")
        return " ".join(parts)

    async def run_tools(self, text: str, tools: list[dict], call_tool: ToolCaller, today: date) -> str:
        low = text.lower()
        pid = m.group(0).upper() if (m := re.search(r"\bPT-\d{4}\b", text, re.I)) else None
        dob = m.group(0) if (m := re.search(r"\[DOB_\d+\]", text)) else None
        slot = m.group(0).upper() if (m := re.search(r"\bS-\d{4}\b", text, re.I)) else None
        appt = m.group(0).upper() if (m := re.search(r"\bA-\d{3,}\b", text, re.I)) else None
        need_id = "Please share your patient ID (like PT-1001) and your date of birth so I can verify you."

        if appt and re.search(r"\bcancel", low):
            if not (pid and dob):
                return need_id
            r = await call_tool("cancel_appointment", {"patient_id": pid, "date_of_birth": dob, "appointment_id": appt})
            return f"Done. Appointment {r['appointment_id']} is cancelled." if r.get("ok") else r["error"]

        if slot and re.search(r"\bbook", low):
            if not (pid and dob):
                return need_id
            reason = m.group(1).strip() if (m := re.search(r"\b(?:for|reason:?)\s+(?!PT-)([a-z][^,.;]{2,60})", text, re.I)) else "Consultation"
            r = await call_tool("book_appointment", {"patient_id": pid, "date_of_birth": dob, "slot_id": slot,
                                                     "reason": reason})
            if not r.get("ok"):
                return r["error"]
            return (f"Booked. Your appointment {r['appointment_id']} is with {r['doctor']} ({r['department']}) on "
                    f"{r['starts_at'][:10]} at {_fmt_time(r['starts_at'])}. Please arrive 10 minutes early.")

        if re.search(r"\bmy (upcoming |next )?appointments?\b|\bwhen is my\b", low):
            if not (pid and dob):
                return need_id
            r = await call_tool("get_patient_appointments", {"patient_id": pid, "date_of_birth": dob})
            if not r.get("ok"):
                return r["error"]
            if not r["appointments"]:
                return "You have no upcoming appointments."
            lines = [f"- {a['appointment_id']}: {a['starts_at'][:10]} at {_fmt_time(a['starts_at'])} with "
                     f"{a['doctor']} ({a['department']})" for a in r["appointments"]]
            return "Your upcoming appointments:\n" + "\n".join(lines)

        if re.search(r"\b(register|sign me up|intake|new patient)\b", low):
            name = m.group(1).strip() if (m := re.search(r"\b(?:my name is|i am|i'm|name:)\s+([A-Za-z][A-Za-z .]{1,60}?)(?=[,.;]|\s+(?:and|my|phone)\b|$)", text, re.I)) else None
            phone = m.group(0) if (m := re.search(r"\[PHONE_\d+\]", text)) else None
            reason = m.group(1).strip() if (m := re.search(r"\b(?:for|because of|reason:?|about)\s+([a-z][^,.;]{2,80})", text, re.I)) else None
            missing = [label for label, v in (("full name", name), ("mobile number", phone), ("reason for visit", reason)) if not v]
            if missing:
                return "To register you as a new patient I need your " + ", ".join(missing) + "."
            r = await call_tool("create_intake_record", {"full_name": name, "phone": phone, "reason_for_visit": reason,
                                                         "preferred_department": find_department(text) or "General Medicine"})
            if not r.get("ok"):
                return r["error"]
            return (f"Thanks, {name}. Your intake record {r['intake_id']} is saved for {r['preferred_department']}. "
                    f"{r['next_step']}")

        dep = find_department(text)
        if re.search(r"\bdepartments?\b", low) and not dep:
            r = await call_tool("list_departments", {})
            return "Our departments: " + ", ".join(d["department"] for d in r["departments"]) + "."

        if dep:
            day = find_date(text, today) or today + timedelta(days=1)
            r = await call_tool("list_free_slots", {"department": dep, "date": day.isoformat(), "limit": 5})
            if not r.get("ok"):
                return r["error"]
            if not r["slots"]:
                return f"There are no free {dep} slots on {day.isoformat()} (the clinic is closed on Sundays). Try another day?"
            lines = [f"- {s['slot_id']}: {_fmt_time(s['starts_at'])} with {s['doctor']}" for s in r["slots"]]
            return (f"Free {dep} slots on {day.isoformat()}:\n" + "\n".join(lines) +
                    "\nTo book, reply with the slot ID, your patient ID and your date of birth.")

        return "I can help with free slots, booking, cancelling or viewing appointments, and new-patient registration. What would you like to do?"


def wants_tools(text: str) -> bool:
    """Rule-based check: does this message need the appointment tools rather than the documents?"""
    low = text.lower()
    if re.search(r"\b(PT-\d{4}|S-\d{4}|A-\d{3,})\b", text, re.I):
        return True
    if re.search(r"\bmy (upcoming |next )?appointments?\b|\bwhen is my\b", low) and not re.search(r"\b(fee|policy|how)\b", low):
        return True
    if re.search(r"\b(register|sign me up|intake)\b", low) and re.search(r"\[PHONE_\d+\]|\bmy name is\b", text, re.I):
        return True
    if re.search(r"\b(free|available|open)\s+(slots?|appointments?|times?)\b|\bslots?\b", low):
        return True
    if find_department(text) and re.search(r"\b(book|appointment|see a|consult)\b", low) and \
            re.search(r"\b(today|tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|\d{4}-\d{2}-\d{2})\b", low):
        return True
    if re.search(r"\b(list|which|what) (of )?(your |the )?departments\b", low):
        return True
    return False


# ======================================================================================
# Anthropic (Claude) provider
# ======================================================================================

class AnthropicLLM:
    def __init__(self, model: str, client: Any = None, max_steps: int = 6) -> None:
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self._client = client
        self.model = model
        self.name = f"anthropic:{model}"
        self.max_steps = max_steps

    def _text(self, response: Any) -> str:
        return "".join(b.text for b in response.content if getattr(b, "type", "") == "text").strip()

    def classify(self, text: str) -> str:
        r = self._client.messages.create(model=self.model, max_tokens=5, system=ROUTER_SYSTEM,
                                         messages=[{"role": "user", "content": text}])
        word = self._text(r).lower()
        return next((w for w in ("tools", "off_topic", "faq") if w in word), "faq")

    def answer_from_context(self, question: str, chunks: list[Chunk]) -> str:
        r = self._client.messages.create(
            model=self.model, max_tokens=400, system=FAQ_SYSTEM,
            messages=[{"role": "user", "content": f"Clinic documents:\n{format_context(chunks)}\n\nQuestion: {question}"}])
        return self._text(r)

    async def run_tools(self, text: str, tools: list[dict], call_tool: ToolCaller, today: date) -> str:
        system = TOOLS_SYSTEM.format(today=today.isoformat(), weekday=today.strftime("%A"))
        messages: list[dict] = [{"role": "user", "content": text}]
        for _ in range(self.max_steps):
            r = self._client.messages.create(model=self.model, max_tokens=800, system=system, tools=tools,
                                             messages=messages)
            tool_uses = [b for b in r.content if getattr(b, "type", "") == "tool_use"]
            if not tool_uses:
                return self._text(r)
            messages.append({"role": "assistant", "content": r.content})
            results = []
            for block in tool_uses:
                output = await call_tool(block.name, dict(block.input))
                results.append({"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output)})
            messages.append({"role": "user", "content": results})
        return "Sorry, I couldn't finish that. Please call the front desk."


# ======================================================================================
# OpenAI provider
# ======================================================================================

class OpenAILLM:
    def __init__(self, model: str, client: Any = None, max_steps: int = 6) -> None:
        if client is None:
            from openai import OpenAI

            client = OpenAI()
        self._client = client
        self.model = model
        self.name = f"openai:{model}"
        self.max_steps = max_steps

    def _chat(self, messages: list[dict], **kwargs: Any) -> Any:
        return self._client.chat.completions.create(model=self.model, messages=messages, **kwargs).choices[0].message

    def classify(self, text: str) -> str:
        word = (self._chat([{"role": "system", "content": ROUTER_SYSTEM}, {"role": "user", "content": text}]).content
                or "").lower()
        return next((w for w in ("tools", "off_topic", "faq") if w in word), "faq")

    def answer_from_context(self, question: str, chunks: list[Chunk]) -> str:
        msg = self._chat([{"role": "system", "content": FAQ_SYSTEM},
                          {"role": "user", "content": f"Clinic documents:\n{format_context(chunks)}\n\nQuestion: {question}"}])
        return (msg.content or "").strip()

    async def run_tools(self, text: str, tools: list[dict], call_tool: ToolCaller, today: date) -> str:
        system = TOOLS_SYSTEM.format(today=today.isoformat(), weekday=today.strftime("%A"))
        fn_tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                      "parameters": t["input_schema"]}} for t in tools]
        messages: list[dict] = [{"role": "system", "content": system}, {"role": "user", "content": text}]
        for _ in range(self.max_steps):
            msg = self._chat(messages, tools=fn_tools)
            if not msg.tool_calls:
                return (msg.content or "").strip()
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": c.id, "type": "function",
                                             "function": {"name": c.function.name, "arguments": c.function.arguments}}
                                            for c in msg.tool_calls]})
            for call in msg.tool_calls:
                output = await call_tool(call.function.name, json.loads(call.function.arguments or "{}"))
                messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(output)})
        return "Sorry, I couldn't finish that. Please call the front desk."


def get_llm(provider: str, anthropic_model: str, openai_model: str) -> LLM:
    if provider == "anthropic":
        return AnthropicLLM(anthropic_model)
    if provider == "openai":
        return OpenAILLM(openai_model)
    return MockLLM()
