import pytest

from clinic_agent.config import PROJECT_ROOT
from clinic_agent.rag.embeddings import HashingEmbedder
from clinic_agent.rag.store import KnowledgeBase, chunk_markdown, load_knowledge_base

KB = PROJECT_ROOT / "data" / "knowledge_base"


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase(KB, None, HashingEmbedder())


def test_chunks_are_per_section_with_titles():
    chunks = chunk_markdown(KB / "appointments_policy.md")
    assert {c.section for c in chunks} >= {"How to book", "Cancellations and rescheduling"}
    assert all(c.title == "Appointments policy" for c in chunks)
    assert len(load_knowledge_base(KB)) >= 20


def test_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.embed(["clinic opening hours", "clinic opening hours"])
    assert a == b and abs(sum(x * x for x in a) - 1.0) < 1e-6


@pytest.mark.parametrize("question,expected_section", [
    ("What are your timings on Saturday?", "Opening hours"),
    ("Can I pay using UPI?", "Payment methods"),
    ("Is there a fee if I cancel?", "Cancellations and rescheduling"),
    ("What do I need to bring for my first visit?", "What to bring on your first visit"),
    ("How do I get a copy of my medical records?", "Getting a copy of your records"),
    ("When is blood sample collection?", "Lab services"),
])
def test_retrieval_finds_the_right_section(kb, question, expected_section):
    assert kb.search(question, top_k=3)[0].section == expected_section


def test_citation_format(kb):
    top = kb.search("Do you accept cheques?", top_k=1)[0]
    assert top.citation == "billing_and_insurance.md > Payment methods"
