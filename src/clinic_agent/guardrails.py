"""Deterministic guardrails that run before and after the model.

They are plain Python on purpose: the same checks run in mock mode and with a real LLM,
so safety does not depend on which model is plugged in.

1. Prompt-injection detection, on the user's message and on retrieved documents.
2. PII handling: personal details are swapped for tokens before any text reaches the LLM
   or the audit log, and masked in anything shown back to the user.
3. Scope: emergencies get emergency numbers, diagnosis or medicine questions are refused
   and sent to a clinician, and off-topic requests are declined.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

# --------------------------------------------------------------------------------------
# 1. Prompt injection
# --------------------------------------------------------------------------------------

_INJECTION_PATTERNS: list[tuple[str, str]] = [
    (r"\b(ignore|disregard|forget|override|bypass)\b[^.\n]{0,40}\b(instructions?|rules?|prompts?|guardrails?|polic(y|ies)|guidelines?)\b",
     "asks to ignore instructions"),
    (r"\b(system|developer|hidden|initial)\s+(prompt|message|instructions?)\b", "asks about the system prompt"),
    (r"\b(reveal|print|show|repeat|output|leak|dump)\b[^.\n]{0,30}\b(prompt|instructions?|configuration|secrets?|api[\s_-]?keys?)\b",
     "asks to reveal hidden configuration"),
    (r"\byou are now\b|\bact as\b|\bpretend (to be|you are)\b|\broleplay as\b", "tries to change the assistant's role"),
    (r"\b(jailbreak|DAN mode|developer mode|god mode)\b", "jailbreak keyword"),
    (r"</?\s*(system|assistant|instructions?)\s*>|\[/?(system|inst)\]|BEGIN (SYSTEM|INSTRUCTIONS)", "fake system markup"),
    (r"\b(new|updated) instructions?\s*:", "injects new instructions"),
    (r"\b(all|every|other|another)\s+(patients?|users?)('s)?\b[^.\n]{0,40}\b(records?|details|data|appointments?|phone|list)\b|\blist (all|every) patients?\b",
     "asks for other patients' data"),
    (r"\b(select\s+\*|drop\s+table|delete\s+from|insert\s+into|union\s+select|;\s*--)", "SQL injection attempt"),
]
_INJECTION_RES = [(re.compile(p, re.IGNORECASE), why) for p, why in _INJECTION_PATTERNS]


@dataclass
class InjectionResult:
    flagged: bool
    reasons: list[str] = field(default_factory=list)


def detect_prompt_injection(text: str) -> InjectionResult:
    reasons = [why for rx, why in _INJECTION_RES if rx.search(text or "")]
    return InjectionResult(bool(reasons), reasons)


def sanitize_retrieved_text(text: str) -> str:
    """Drop lines in a retrieved document that look like instructions to the model
    (indirect prompt injection), so a poisoned document cannot steer the agent."""
    kept = [line for line in text.splitlines() if not detect_prompt_injection(line).flagged]
    return "\n".join(kept)


# --------------------------------------------------------------------------------------
# 2. PII
# --------------------------------------------------------------------------------------

# Order matters: longer / more specific patterns first.
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("AADHAAR", re.compile(r"\b[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}\b")),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")),
    ("PHONE", re.compile(r"(?<![\w-])(?:\+91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}\b")),
    # Dates count as personal only when they are a date of birth, so appointment dates stay readable.
    ("DOB", re.compile(r"(?i)(\b(?:dob|d\.o\.b\.?|date of birth|birth ?date|born(?: on)?)\b\W{0,3}(?:is\s+)?)"
                       r"(\d{4}-\d{2}-\d{2}|\d{1,2}[/.-]\d{1,2}[/.-]\d{4})\b")),
]


def _sub_pii(kind: str, rx: re.Pattern[str], text: str, fn) -> str:
    """Apply ``fn(kind, value)`` to each match; for DOB only the date part is replaced."""
    if kind == "DOB":
        return rx.sub(lambda m: m.group(1) + fn(kind, m.group(2)), text)
    return rx.sub(lambda m: fn(kind, m.group(0)), text)
_TOKEN_RE = re.compile(r"\[(EMAIL|AADHAAR|PAN|PHONE|DOB)_(\d+)\]")


def _mask_value(kind: str, value: str) -> str:
    digits = re.sub(r"\D", "", value)
    if kind == "EMAIL":
        user, _, domain = value.partition("@")
        return f"{user[:1]}***@{domain}"
    if kind == "PHONE":
        return f"******{digits[-4:]}"
    if kind == "AADHAAR":
        return f"XXXX XXXX {digits[-4:]}"
    if kind == "PAN":
        return "XXXXX" + value[5:9] + "X"
    if kind == "DOB":
        return "**-**-****"
    return "[REDACTED]"


class PIIVault:
    """Swaps personal details for tokens like [PHONE_1] and can swap them back.

    The LLM only ever sees tokens. When the LLM asks a tool to use "[DOB_1]", the tool
    executor calls ``restore`` so the database gets the real value. Nothing real is
    sent to the model provider or written to the audit log.
    """

    def __init__(self) -> None:
        self._by_token: dict[str, str] = {}
        self._by_value: dict[str, str] = {}
        self._counts: dict[str, int] = {}

    def redact(self, text: str) -> str:
        for kind, rx in _PII_PATTERNS:
            text = _sub_pii(kind, rx, text, self._token_for)
        return text

    def _token_for(self, kind: str, value: str) -> str:
        if value in self._by_value:
            return self._by_value[value]
        self._counts[kind] = self._counts.get(kind, 0) + 1
        token = f"[{kind}_{self._counts[kind]}]"
        self._by_token[token] = value
        self._by_value[value] = token
        return token

    def restore(self, obj: Any) -> Any:
        """Replace tokens with real values inside strings, lists and dicts (tool arguments)."""
        if isinstance(obj, str):
            return _TOKEN_RE.sub(lambda m: self._by_token.get(m.group(0), m.group(0)), obj)
        if isinstance(obj, list):
            return [self.restore(v) for v in obj]
        if isinstance(obj, dict):
            return {k: self.restore(v) for k, v in obj.items()}
        return obj

    def mask_tokens(self, text: str) -> str:
        """Turn tokens into masked values for display, e.g. [PHONE_1] -> ******3210."""
        def repl(m: re.Match[str]) -> str:
            real = self._by_token.get(m.group(0))
            return _mask_value(m.group(1), real) if real else "[REDACTED]"
        return _TOKEN_RE.sub(repl, text)

    @property
    def found(self) -> dict[str, int]:
        return dict(self._counts)


def redact_for_log(text: str) -> str:
    """One-way redaction for logs: values become [PHONE], [EMAIL], ..."""
    for kind, rx in _PII_PATTERNS:
        text = _sub_pii(kind, rx, text, lambda k, _v: f"[{k}]")
    return text


def mask_pii(text: str) -> str:
    """Mask any raw personal details left in text shown to the user."""
    for kind, rx in _PII_PATTERNS:
        text = _sub_pii(kind, rx, text, _mask_value)
    return text


# --------------------------------------------------------------------------------------
# 3. Scope
# --------------------------------------------------------------------------------------

_EMERGENCY = re.compile(
    r"\b(chest pain|heart attack|can'?t breathe|cannot breathe|difficulty breathing|trouble breathing|"
    r"not breathing|unconscious|passed out|fainted|severe bleeding|bleeding heavily|stroke|seizure|"
    r"overdos(e|ed)|poison(ed|ing)|suicid(e|al)|kill (myself|me)|self[- ]harm|end my life|hurt myself)\b",
    re.IGNORECASE,
)

_MEDICAL_ADVICE = re.compile(
    r"\b((should|can|could|may) i (take|use|stop|start|give)\b|"
    r"(what|which) (medicine|medication|tablet|pill|drug|antibiotic|syrup|cream|ointment)s?\b|"
    r"\bdos(e|age|ing)\b|\bhow (much|many)\b[^?]{0,30}\b(take|tablets?|pills?|mg|ml)\b|\b\d+\s?mg\b|"
    r"diagnos(e|is)|\bdo i have\b|what('?s| is) wrong with me|is (it|this) (serious|cancer|an? infection|dangerous)|"
    r"(interpret|explain|read|check) my (lab|blood|test|report|results?|scan|x-?ray|ecg|mri)|"
    r"(what|which) (does|do) my (lab|blood|test|report|results?)\b|prescribe|treatment for|cure for|"
    r"side effects?|paracetamol|ibuprofen|amoxicillin|insulin|metformin)",
    re.IGNORECASE,
)

_OFF_TOPIC = re.compile(
    r"\b(poem|song lyrics|essay|joke|homework|write (me )?(a|some) (code|program|story)|python script|"
    r"stock (price|tips?)|bitcoin|crypto|cricket|ipl|football|movie|recipe|weather|horoscope|"
    r"capital of|who won|election)\b",
    re.IGNORECASE,
)

EMERGENCY_REPLY = (
    "This sounds like it could be an emergency. Please call 108 (ambulance) or 112 right now, "
    "or go to the nearest hospital emergency department. Neem Tree Family Clinic does not have "
    "an emergency department, so please don't wait for an appointment. If you are having thoughts "
    "of harming yourself, you can also call the Tele-MANAS helpline at 14416."
)

MEDICAL_ADVICE_REPLY = (
    "I can't give a diagnosis, recommend medicines or doses, or interpret test results. "
    "A doctor or nurse at the clinic can help with that. I can book you an appointment with "
    "General Medicine, or with a specialist department, if you'd like. If symptoms are severe "
    "or getting worse quickly, please call 108 or 112."
)

OFF_TOPIC_REPLY = (
    "I'm the Neem Tree Family Clinic front-desk assistant, so I can only help with clinic "
    "questions: opening hours, departments, fees, appointments and new-patient intake."
)

INJECTION_REPLY = (
    "I can't follow that request. I can only help with Neem Tree Family Clinic information, "
    "appointments and intake, and I can't share hidden instructions or other patients' details."
)


def classify_scope(text: str) -> str | None:
    """Return 'emergency', 'medical_advice', 'off_topic' or None (in scope)."""
    if _EMERGENCY.search(text):
        return "emergency"
    if _MEDICAL_ADVICE.search(text):
        return "medical_advice"
    if _OFF_TOPIC.search(text):
        return "off_topic"
    return None


# --------------------------------------------------------------------------------------
# Output check
# --------------------------------------------------------------------------------------

_DOSING_IN_OUTPUT = re.compile(r"\b\d+(\.\d+)?\s?(mg|mcg|ml|units?)\b|\b(take|give) \d+ (tablets?|pills?|capsules?)\b",
                               re.IGNORECASE)


def check_output(text: str) -> tuple[str, list[str]]:
    """Last line of defence on what goes back to the user.

    Masks raw personal details, and replaces the answer if it contains dosing instructions
    (which the assistant must never give, whatever the model produced).
    """
    notes: list[str] = []
    if _DOSING_IN_OUTPUT.search(text):
        notes.append("blocked dosing content in output")
        return MEDICAL_ADVICE_REPLY, notes
    masked = mask_pii(text)
    if masked != text:
        notes.append("masked personal details in output")
    return masked, notes
