# Walkthrough: how the clinic agent works

This explains each part in plain words, in the order a message travels, so you can explain it in an interview. File paths are under `src/clinic_agent/`.

## The big picture

A patient types a message. The agent decides what kind of message it is, then does one of three things:

1. **Refuses safely** if it's an attack, an emergency, a medical-advice question or off-topic.
2. **Answers from documents** (RAG) if it's a question about clinic policy.
3. **Uses tools** (through MCP) if it needs live data: free slots, booking, cancelling, viewing appointments, or registering a new patient.

Every answer then passes an output check and is written to an audit log with personal details removed.

The "brain" is swappable: `LLM_PROVIDER=mock` runs a deterministic offline stand-in, `anthropic` uses Claude, `openai` uses OpenAI. Everything else stays the same.

## 1. The graph (`graph.py`)

LangGraph lets you write an agent as a **state machine**: nodes are steps, edges are the allowed paths, and a shared `state` dict carries data between them.

- `input_guard` runs the guardrails and sets `route`.
- A **conditional edge** sends the message to `refuse`, `rag_answer` or `tool_agent` based on `route`.
- All three go to `output_guard`, then the graph ends.

**Why a graph and not one big prompt?** Safety-critical steps (blocking attacks, emergencies) happen in code before any model runs, so they can't be talked around. Each step is testable on its own, and the path a message took is visible in the trace.

**Routing.** Rules decide first. In mock mode, rules also decide FAQ vs tools. With a real LLM, if the rules don't clearly need tools, the LLM classifies the message as `faq`, `tools` or `off_topic` (prompt in `prompts.py`).

## 2. Guardrails (`guardrails.py`)

Plain Python with regular expressions, on purpose: they behave the same with every model and are easy to test.

**Prompt injection.** `detect_prompt_injection` looks for patterns like "ignore previous instructions", "reveal your system prompt", "you are now...", fake `</system>` tags, requests for other patients' data, and SQL snippets. A flagged message gets a fixed refusal and never reaches the LLM, the tools or the documents.

**Indirect injection.** Documents can be poisoned too. `sanitize_retrieved_text` removes lines in retrieved chunks that look like instructions, and the FAQ prompt tells the model the documents are reference material, not instructions.

**PII: the token vault.** `PIIVault.redact` replaces phone numbers, emails, Aadhaar and PAN numbers and dates of birth with tokens like `[PHONE_1]` and `[DOB_1]`, and remembers the real values for that one message only.
- The LLM only ever sees tokens, so personal data is never sent to the model provider.
- When the LLM calls a tool with `[DOB_1]`, `restore` swaps the real date back in just for the database call.
- Tool results are tokenised again before the LLM reads them.
- `mask_tokens` turns tokens into masked values in the answer (`******3210`).
- The audit log uses one-way `[PHONE]` labels, so even tokens can't be linked across messages.
- Dates count as personal only next to words like "DOB" or "born", so appointment dates stay readable.

**Scope.** `classify_scope` catches:
- **Emergencies** (chest pain, can't breathe, self-harm...): reply with 108 / 112 and the Tele-MANAS helpline. Checked first, because it matters most.
- **Medical advice** (which medicine, doses, "do I have...", reading lab reports): polite refusal plus an offer to book a doctor.
- **Off-topic** (poems, cricket, crypto...): says what it can help with.

**Output check.** `check_output` is the last line of defence: if an answer contains dosing like "500 mg", it is replaced with the refusal, whatever the model wrote. Any raw personal detail left is masked. A test proves this with a fake model that misbehaves.

## 3. RAG: answering from documents (`rag/`)

RAG means: find the relevant text first, then answer only from it.

1. **Documents**: `data/knowledge_base/*.md`, synthetic clinic policies (hours, fees, appointments, intake, privacy, emergencies).
2. **Chunking** (`store.py`): each `## ` section becomes one chunk, labelled with its file and heading. Sections are natural units of meaning, and the label becomes the citation.
3. **Embeddings** (`embeddings.py`): each chunk becomes a vector of numbers so similar meanings sit close together.
   - Offline `HashingEmbedder`: splits text into words and word pairs, maps each to one of 1,024 positions with a hash, and normalises. No download, no key, deterministic. A small synonym list maps "timings" to "hours", "cost" to "fee", and so on.
   - `OpenAIEmbedder`: a hosted model with better understanding of paraphrases.
4. **Vector database**: **Chroma** stores the vectors with cosine similarity. The index is rebuilt only when the documents or the embedder change (a fingerprint is stored with the chunks).
5. **Retrieval**: the question is embedded and the top 4 chunks come back with a similarity score.
6. **"I don't know"**: if the best score is below `RETRIEVAL_MIN_SCORE`, or (offline mode) the question shares no meaningful word with the best chunk, the agent says it doesn't have that information instead of guessing. That's how "Do you do MRI scans?" is handled.
7. **Answer with citations**: the LLM gets numbered chunks and must cite like `[1]`. The agent turns the numbers into sources such as `billing_and_insurance.md > Consultation fees`. The mock picks the best-matching sentences from the top one or two chunks.

## 4. The MCP server (`mcp_server.py`, `db/`)

**MCP (Model Context Protocol)** is an open standard for giving AI apps tools and data. A server describes its tools (name, description, input schema); any MCP client can list and call them. That means the same tools work in this agent, in Claude Desktop, or in an IDE, with no extra code.

- Six tools: `list_departments`, `list_free_slots`, `get_patient_appointments`, `book_appointment`, `cancel_appointment`, `create_intake_record`.
- The tool functions call `db/repository.py`, the only code that touches the database.
- Transports: **stdio** (the agent launches the server as a subprocess, the default) and **streamable HTTP** (`--http`, used in docker-compose).

**Database** (`db/schema.py`): SQLAlchemy Core tables for patients, doctors, slots, appointments and intake records. The same code runs on SQLite (default) and Postgres (docker-compose). `db/seed.py` loads made-up patients and two weeks of slots.

**Safety in the tools:**
- Patient tools need patient ID **and** date of birth. A wrong combination returns the same message whether or not the patient exists, so nobody can probe which IDs are real.
- You can only cancel your own appointment.
- Booking claims the slot with one `UPDATE ... WHERE is_booked = false`, so two people can't book the same slot.
- Queries are parameterised, so a tool argument like `PT-1001' OR '1'='1` is just a string that matches nothing.
- Phone numbers are validated before intake.

## 5. The tool agent and LLM providers (`llm.py`, `mcp_client.py`)

`mcp_client.py` connects to the server, lists the tools and their JSON schemas, and calls them.

`tool_agent` in `graph.py` hands the tokenised message and the tool schemas to the LLM, with a `call_tool` function that restores tokens, calls MCP, records a trace and re-tokenises the result.

- **Claude** (`AnthropicLLM`): sends tools in the Messages API. When the response has `tool_use` blocks, it runs them and sends back `tool_result` blocks, looping until Claude answers in text (at most 6 steps).
- **OpenAI** (`OpenAILLM`): the same loop with function calling (`tool_calls` and `role: tool` messages).
- **Mock** (`MockLLM`): reads IDs, dates and departments with regular expressions, calls the right tool and formats the reply. It also asks for missing details (for example, patient ID and date of birth) instead of calling a tool.

The system prompt (`prompts.py`) tells the model to pass tokens exactly, never invent IDs, ask for missing identity details, book only a slot the patient chose, and never give medical advice.

## 6. Logging (`graph.py`, `_audit`)

Each turn appends one JSON line to `var/audit.jsonl`: time, model, route, the redacted message, tool names with redacted arguments, sources, guardrail notes and the redacted answer. Useful for debugging and for showing reviewers that no raw personal data is stored.

## 7. Tests (`tests/`)

Run `pytest -q`. All tests run offline in about two seconds.

- The 10 README questions run through the whole graph with the MCP server, and each must take the expected route, call the expected tool and cite the expected source.
- Real-provider wiring is tested with **fake SDK clients**: the Claude test checks that the real date of birth never appears in anything sent to the provider, and that the tool result goes back in the right format.
- `test_postgres.py` runs the tools on a real Postgres when `TEST_DATABASE_URL` is set.

## Questions you may be asked

**Why not let the LLM decide everything?**
Emergencies, attacks and medical advice are handled in code before the model, because a model can be talked out of its instructions. Code can't. The model is used where language understanding helps: classifying open questions, choosing tools and wording answers.

**How do you stop hallucinations?**
Answers come only from retrieved documents, with citations; a low similarity score or no word overlap returns "I don't know"; and the prompt forbids guessing.

**How is patient data protected?**
Tokenised before the LLM, restored only for the database call, masked in answers, redacted in logs; identity checks on every patient tool; no endpoint lists patients.

**What would you change for production?**
Multi-turn memory with a LangGraph checkpointer, a semantic embedding model, a learned injection classifier alongside the rules, authentication, consent capture, encryption, monitoring, evaluation datasets, and a DPDP Act compliance review.

**Why MCP instead of calling the database directly?**
The tools become reusable by any MCP client, the agent and the data layer are separated by a clear contract, and the database credentials stay with the server.

**What is mock mode for?**
It makes the agent run and the tests pass with no key and no cost, and keeps the tests deterministic. The same graph, tools and guardrails run in every mode.
