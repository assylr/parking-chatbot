# Parking Chatbot

Chatbot for parking space reservations: answers questions via RAG, collects booking details, escalates to a human admin for approval, and records approved bookings through an MCP server. LangGraph orchestrates the whole pipeline.

Course project, also a CV piece. Full requirements: `tech-spec.md` (local only, gitignored).

## Stack

- Python 3.12, managed with uv (`uv_build` backend, src layout: `src/parking_chatbot/`)
- LangChain + LangGraph
- LLM provider: OpenAI (`langchain-openai`)
- Vector DB (static data): Milvus Lite (local file)
- Embeddings: OpenAI `text-embedding-3-small`
- Chunking: split markdown on headings
- SQL DB (dynamic data: prices, hours, availability): SQLite (`data/parking.db`)
- Admin channel (Stage 2): FastAPI REST API (`admin_api.py`, Bearer-token auth + Swagger UI at `/docs`)
- PII guardrails: Microsoft Presidio (`presidio-analyzer` + `presidio-anonymizer`) with spaCy `en_core_web_sm` + custom recognizers

## Commands

- `uv sync` — install dependencies
- `uv add <pkg>` / `uv add --dev <pkg>` — add a dependency
- `uv run parking-chatbot` — run the app
- `uv run pytest` — run tests

## Conventions

- Secrets live in `.env`, never committed.
- pytest, at least 2 tests per module (spec requirement).
- Small commits, one per working step.

## Roadmap

Stage 1 — RAG chatbot
- [x] M0 Setup: dependencies, `.env`, first commit
- [x] M1 Terminal chat loop calling the LLM (no RAG)
- [x] M2 RAG over static docs stored in the vector DB
- [x] M3 Dynamic data in SQL, exposed to the LLM as tools
- [x] M4 Reservation collection: name, surname, car number, reservation period
- [x] M5 PII guardrails + evaluation report (Recall@K, Precision, latency)

Stage 2 — Human-in-the-loop
- [x] M6 Admin agent: send reservation request, receive approve/reject

Stage 3 — MCP
- [x] M7 MCP server appends approved bookings to a file: `Name | Car Number | Reservation Period | Approval Time`; secured against unauthorized access

Stage 4 — Orchestration
- [x] M8 LangGraph graph (chat → admin approval → recording), integration + load tests, architecture docs

Cross-cutting: GitHub Actions CI, README (setup, usage, structure).

## Decisions

Record each architectural decision with a one-line "why".

- **LLM provider: OpenAI** — already have API credit.
- **Vector DB: Milvus Lite** — on the spec's list, runs from a local file with no Docker; same `pymilvus` API as full Milvus if we ever need a server.
- **Embeddings: `text-embedding-3-small`** — cheap, same provider/key. Docs and queries must use the same model.
- **Chunking: split on markdown headings** — docs are hand-written, so sections are natural, meaningful boundaries. Prepend doc title + parent headings to chunk text so chunks keep context.
- **Knowledge base: synthetic docs** — real operator sites bring copyright issues and real people's contact data, and have no internal docs or planted test cases.
- **Sensitive data: layered defence** — (1) ingest only what's needed, (2) tag chunks with `access` (`public`/`internal`, from folder) and filter at retrieval — customer agent sees `public` only, admin agent (Stage 2) may see `internal`, (3) Presidio output filter for PII that slipped into public docs. Customer PII (bookings) never goes into the vector DB.
- **Planted leak (intentional, do not "fix")**: `data/docs/public/faq.md` contains the night manager's personal phone/email. Layer 2 can't catch it; layer 3 must. Used to demo guardrails in M5.
- **Layout: flat modules first, packages only when a module grows.** Shared `config.py` + `vectorstore.py` so ingestion and retrieval can't drift apart (e.g. different embedding models). Agent logic separate from terminal I/O.
- **RAG pattern: tool-calling (`search_parking_docs`)** — LLM skips retrieval on greetings/off-topic queries, hardcodes `access="public"` inside the tool so prompt injection cannot request internal docs, and lets M3 SQL tools plug into the same loop.
- **Dynamic data: SQLite + predefined parameterized tools** — prices, opening hours, and live availability change frequently and need exact lookups rather than vector similarity; predefined read-only tools (`get_pricing`, `get_operating_hours`, `check_availability`) avoid SQL injection and schema hallucinations compared to raw Text-to-SQL.
- **Reservation collection: Pydantic validation + `submit_reservation` tool + SQLite persistence** — enforces SkyPark booking rules (non-empty names, normalized plate, 1h–14d duration, ≤60d ahead) in code rather than relying solely on prompt compliance; stores `pending` bookings in SQLite (never Milvus) ready for Stage 2 admin approval.
- **PII guardrails: two-stage Presidio + spaCy `en_core_web_sm` filter** — scrubs `PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, and financial PII from retrieved RAG chunks before the LLM sees them (catching the planted `faq.md` leak), plus a final output safety net on contact/financial PII so customer names in reservation confirmations are preserved; replaces Presidio's default `EmailRecognizer` with an offline regex recognizer to avoid runtime `tldextract` HTTP calls.
- **Admin HITL channel (Stage 2): FastAPI REST API + second LangChain agent (`admin_agent.py`)** — zero external bot/token setup for grading and CI, interactive Swagger UI (`/docs`) for human approve/reject, Bearer-token auth, and `TestClient` compatibility for offline integration tests; Agent 2 uses `access="internal"` docs + SQLite pre-checks (5% drive-up capacity buffer, plate overlaps, watch list) and never leaks watch-list notes to customers.
- **MCP recording server (Stage 3): secured FastAPI JSON-RPC 2.0 MCP server (`mcp_server.py` + `mcp_client.py`)** — implements Streamable HTTP MCP (`initialize`, `tools/list`, `tools/call`) with Bearer-token auth (`secrets.compare_digest`), fixed server-side output path (no path traversal), newline/pipe sanitization (no log-line injection), `fcntl.flock` concurrency locking, and idempotent deduplication writing `Name | Car Number | Reservation Period | Approval Time`.
- **Orchestration (Stage 4): LangGraph `StateGraph` (`graph.py`) with `MemorySaver` checkpointing** — explicitly coordinates `chatbot` → `admin_approval` → `mcp_recording` with conditional edges and `contextvars`-based booking capture so standalone and orchestrated modes stay clean, thread-safe, and easy to integration- and load-test.

## Layout (planned)

```
data/docs/public/      # customer-facing knowledge base
data/docs/internal/    # staff-only docs
src/parking_chatbot/
  config.py            # model names, paths, k, collection name
  vectorstore.py       # embeddings + Milvus connection (shared)
  ingest.py            # load → split → tag → store (`parking-ingest` command)
  retrieval.py         # retrieve(query, k) + tool wrapper
  agent.py             # LLM + tools + tool-call loop
  cli.py               # terminal loop → main()
tests/
```

Milvus `.db` file is generated by ingestion — gitignore it.
