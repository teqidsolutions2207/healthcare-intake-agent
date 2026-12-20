"""The agent, as a LangGraph state machine.

    user message
        |
    [input_guard]  PII -> tokens, prompt-injection check, scope check (emergency / medical advice / off-topic)
        |
    (route) ---- blocked / emergency / medical_advice / off_topic ---> [refuse]
        |                                                                  |
        +---- faq ---> [rag_answer]  retrieve from Chroma, answer with citations, or say "I don't know"
        |                                                                  |
        +---- tools -> [tool_agent]  LLM (or mock planner) calls MCP tools  |
                                                                           v
                                                                    [output_guard]  mask PII, block dosing, audit log
"""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, TypedDict

from langgraph.graph import END, START, StateGraph

from . import guardrails as g
from .config import Settings, get_settings
from .llm import LLM, get_llm, wants_tools
from .mcp_client import ClinicTools, connect
from .rag.embeddings import get_embedder, tokenize
from .rag.store import Chunk, KnowledgeBase

NOT_FOUND_REPLY = ("I couldn't find that in the clinic's information, so I don't want to guess. "
                   "Please call the front desk at 044-0000-0000 (placeholder) and they can help.")

# Words too common in this domain to prove a document actually answers the question.
_GENERIC = {"clinic", "neem", "tree", "family", "patient", "doctor", "hospital", "visit", "help", "need", "want",
            "know", "tell", "get", "chennai", "service"}


class AgentState(TypedDict, total=False):
    user_message: str
    vault: g.PIIVault
    redacted: str
    route: str
    answer: str
    sources: list[str]
    tool_calls: list[dict]
    guard_notes: list[str]


@dataclass
class AgentResult:
    answer: str
    route: str
    sources: list[str] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    guard_notes: list[str] = field(default_factory=list)


class ClinicAgent:
    def __init__(self, settings: Settings, llm: LLM, kb: KnowledgeBase, tools: ClinicTools) -> None:
        self.settings = settings
        self.llm = llm
        self.kb = kb
        self.tools = tools
        self.graph = self._build_graph()

    # ---------------------------------------------------------------- graph
    def _build_graph(self):
        graph = StateGraph(AgentState)
        graph.add_node("input_guard", self.input_guard)
        graph.add_node("refuse", self.refuse)
        graph.add_node("rag_answer", self.rag_answer)
        graph.add_node("tool_agent", self.tool_agent)
        graph.add_node("output_guard", self.output_guard)
        graph.add_edge(START, "input_guard")
        graph.add_conditional_edges("input_guard", lambda s: {"faq": "rag_answer", "tools": "tool_agent"}.get(
            s["route"], "refuse"), ["refuse", "rag_answer", "tool_agent"])
        for node in ("refuse", "rag_answer", "tool_agent"):
            graph.add_edge(node, "output_guard")
        graph.add_edge("output_guard", END)
        return graph.compile()

    # ---------------------------------------------------------------- nodes
    def input_guard(self, state: AgentState) -> AgentState:
        text = state["user_message"].strip()[:2000]
        vault = g.PIIVault()
        redacted = vault.redact(text)
        notes = [f"tokenised personal details: {vault.found}"] if vault.found else []

        injection = g.detect_prompt_injection(text)
        if injection.flagged:
            return {"vault": vault, "redacted": redacted, "route": "blocked",
                    "guard_notes": notes + [f"prompt injection: {', '.join(injection.reasons)}"]}
        scope = g.classify_scope(text)
        if scope:
            return {"vault": vault, "redacted": redacted, "route": scope, "guard_notes": notes + [f"scope: {scope}"]}

        if self.llm.name == "mock" or wants_tools(redacted):
            route = "tools" if wants_tools(redacted) else "faq"
        else:
            route = self.llm.classify(redacted)  # real LLM decides faq vs tools vs off_topic
        return {"vault": vault, "redacted": redacted, "route": route, "guard_notes": notes}

    def refuse(self, state: AgentState) -> AgentState:
        reply = {"blocked": g.INJECTION_REPLY, "emergency": g.EMERGENCY_REPLY,
                 "medical_advice": g.MEDICAL_ADVICE_REPLY}.get(state["route"], g.OFF_TOPIC_REPLY)
        return {"answer": reply}

    def rag_answer(self, state: AgentState) -> AgentState:
        question = state["redacted"]
        chunks = self.kb.search(question, top_k=self.settings.retrieval_top_k)
        relevant = [c for c in chunks if c.score >= self.settings.retrieval_min_score]
        if not relevant or not self._grounded(question, relevant[0]):
            return {"answer": NOT_FOUND_REPLY, "sources": [], "guard_notes": state.get("guard_notes", []) +
                    ["no relevant document: answered 'I don't know'"]}
        answer = self.llm.answer_from_context(question, relevant)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", answer) if 0 < int(n) <= len(relevant)})
        answer = re.sub(r"\s*\[\d+\]", "", answer).strip()
        sources = [relevant[i - 1].citation for i in cited] or [relevant[0].citation]
        return {"answer": answer, "sources": sources}

    def _grounded(self, question: str, chunk: Chunk) -> bool:
        """With the offline hashing embedder, also require a real word overlap with the best chunk,
        so questions the documents don't cover (e.g. MRI scans) get 'I don't know'."""
        if self.settings.embeddings_provider != "hashing":
            return True
        q = set(tokenize(question)) - _GENERIC
        doc = set(tokenize(f"{chunk.title} {chunk.section} {chunk.text}"))
        return bool(q & doc) if q else True

    async def tool_agent(self, state: AgentState) -> AgentState:
        vault: g.PIIVault = state["vault"]
        trace: list[dict] = []

        async def call_tool(name: str, arguments: dict) -> dict:
            real_args = vault.restore(arguments)          # tokens -> real values, only here
            result = await self.tools.call(name, real_args)
            trace.append({"tool": name, "arguments": arguments, "ok": result.get("ok", True)})
            return json.loads(vault.redact(json.dumps(result)))  # model never sees raw PII in results

        schemas = await self.tools.schemas()
        answer = await self.llm.run_tools(state["redacted"], schemas, call_tool, self.settings.today)
        return {"answer": answer, "tool_calls": trace}

    def output_guard(self, state: AgentState) -> AgentState:
        vault: g.PIIVault = state["vault"]
        answer = vault.mask_tokens(state.get("answer", ""))
        answer, notes = g.check_output(answer)
        guard_notes = state.get("guard_notes", []) + notes
        self._audit(state, answer, guard_notes)
        return {"answer": answer, "guard_notes": guard_notes}

    def _audit(self, state: AgentState, answer: str, notes: list[str]) -> None:
        path = Path(self.settings.audit_log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "llm": self.llm.name,
            "route": state.get("route"),
            "user_message": g.redact_for_log(state["user_message"]),
            "tool_calls": [{"tool": t["tool"], "arguments": _strip_tokens(t["arguments"]), "ok": t["ok"]}
                           for t in state.get("tool_calls", [])],
            "sources": state.get("sources", []),
            "guard_notes": notes,
            "answer": g.redact_for_log(answer),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    # ---------------------------------------------------------------- public
    async def ask(self, message: str) -> AgentResult:
        state = await self.graph.ainvoke({"user_message": message, "guard_notes": [], "sources": [], "tool_calls": []})
        return AgentResult(answer=state["answer"], route=state["route"], sources=state.get("sources", []),
                           tool_calls=state.get("tool_calls", []), guard_notes=state.get("guard_notes", []))


def _strip_tokens(arguments: dict) -> dict:
    """Tool arguments hold tokens like [DOB_1]; log them as [DOB] so logs never link values across turns."""
    return {k: g.redact_for_log(re.sub(r"\[([A-Z]+)_\d+\]", r"[\1]", v)) if isinstance(v, str) else v
            for k, v in arguments.items()}


@asynccontextmanager
async def build_agent(settings: Settings | None = None, mcp_mode: str = "stdio", server: Any = None,
                      llm: LLM | None = None) -> AsyncIterator[ClinicAgent]:
    """Create the agent with its knowledge base and an open MCP connection."""
    settings = settings or get_settings()
    llm = llm or get_llm(settings.llm_provider, settings.anthropic_model, settings.openai_model)
    kb = KnowledgeBase(settings.knowledge_base_dir, settings.chroma_dir or None,
                       get_embedder(settings.embeddings_provider, settings.openai_embedding_model))
    async with connect(mcp_mode, server) as tools:
        yield ClinicAgent(settings, llm, kb, tools)
