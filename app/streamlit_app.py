"""A small chat UI for the clinic assistant.

    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from clinic_agent.cli import DEMO_QUESTIONS  # noqa: E402
from clinic_agent.config import get_settings  # noqa: E402
from clinic_agent.db.schema import make_engine  # noqa: E402
from clinic_agent.db.seed import ensure_seeded  # noqa: E402
from clinic_agent.graph import build_agent  # noqa: E402

st.set_page_config(page_title="Clinic intake assistant", page_icon="🩺")
settings = get_settings()


@st.cache_resource
def seed_once() -> bool:
    return ensure_seeded(make_engine(settings.database_url), settings.today)


async def _ask(question: str):
    async with build_agent(settings, mcp_mode="stdio") as agent:
        return await agent.ask(question)


seed_once()
st.title("Neem Tree Family Clinic assistant")
st.caption(f"Demo with synthetic data only. LLM: {settings.llm_provider}. Not medical advice.")

with st.sidebar:
    st.subheader("Try a demo question")
    picked = st.selectbox("Demo questions", [""] + DEMO_QUESTIONS, label_visibility="collapsed")
    st.markdown("Test patient: **PT-1001**, date of birth **1990-05-14**")
    show_trace = st.toggle("Show agent trace", value=True)

if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["text"])

question = st.chat_input("Ask about hours, fees, slots or appointments") or picked
if question and (not st.session_state.history or st.session_state.history[-1].get("q") != question):
    with st.chat_message("user"):
        st.markdown(question)
    result = asyncio.run(_ask(question))
    body = result.answer
    if result.sources:
        body += "\n\n*Sources: " + "; ".join(result.sources) + "*"
    with st.chat_message("assistant"):
        st.markdown(body)
        if show_trace:
            st.json({"route": result.route, "tool_calls": result.tool_calls, "guardrails": result.guard_notes})
    st.session_state.history += [{"role": "user", "text": question}, {"role": "assistant", "text": body, "q": question}]
