# Parking Chatbot — SkyPark Central

Parking space reservation assistant orchestrated by **LangGraph**: answers static policy questions via RAG (Milvus Lite), looks up live pricing/hours/availability in SQLite, collects and validates bookings, escalates to a human administrator via a second LangChain agent + FastAPI dashboard, and records approved bookings through a secured MCP server.

## Stack

- **Language & packaging:** Python 3.12, `uv` (`uv_build`, src layout: `src/parking_chatbot/`)
- **LLM & orchestration:** OpenAI (`gpt-4o-mini`, `text-embedding-3-small`), LangChain, LangGraph (`StateGraph` + `MemorySaver`)
- **Vector DB (static docs):** Milvus Lite (`data/milvus.db`), Markdown `#`/`##` heading chunking
- **SQL DB (dynamic data & bookings):** SQLite (`data/parking.db`)
- **PII guardrails:** Microsoft Presidio (`presidio-analyzer` + `presidio-anonymizer`) + spaCy `en_core_web_sm` + custom offline recognizers
- **Admin HITL portal:** FastAPI + Uvicorn (`admin_api.py`, Bearer auth, Web Dashboard at `/`, Swagger UI at `/docs`)
- **MCP server:** Secured FastAPI JSON-RPC 2.0 server (`mcp_server.py`, Bearer auth, `fcntl.flock`, idempotent appends to `data/approved_reservations.txt`)

## Commands

- `uv sync` — install dependencies (including `en_core_web_sm`)
- `uv run parking-ingest` — rebuild Milvus Lite index from `data/docs/`
- `uv run parking-seed` — reset and seed SQLite (`pricing`, `operating_hours`, `availability`, `watch_list`)
- `uv run parking-mcp-server` — start secured MCP server (`:8002/mcp`)
- `uv run parking-admin-api` — start Admin Web Dashboard (`:8001/`) and REST API (`:8001/docs`)
- `uv run parking-chatbot` — start LangGraph-orchestrated terminal chatbot
- `uv run pytest -v` — run offline unit & integration tests (57 tests, no API calls)
- `uv run ruff check src/ tests/ eval/` — lint codebase
- `uv run python eval/evaluate.py` — run Stage 1 RAG, guardrail & live latency evaluation (`eval/report.md`)
- `uv run python eval/load_test.py --no-write` — run concurrent component & pipeline load tests

## Conventions & Invariants

- **Secrets & generated artifacts:** Keep `.env`, `tech-spec.md`, `*.db`, and `data/approved_reservations.txt` gitignored—never commit secrets or runtime data.
- **Planted PII test case (intentional — do not remove):** `data/docs/public/faq.md` intentionally contains the night manager's personal name/phone/email so Layer 3 Presidio guardrails can be demonstrated and tested.
- **Privilege boundaries:**
  - Customer retrieval (`search_parking_docs`) must always hardcode `access="public"`.
  - Only the Admin Agent (`admin_agent.py`) may retrieve `access="internal"` docs.
  - Customer PII (bookings) lives in SQLite, never in Milvus.
  - Internal watch-list details must never be disclosed to customers.
  - Customer Agent must never have access to the MCP server or `MCP_API_TOKEN`.
- **Testing & style:** Every module in `src/parking_chatbot/` must have ≥ 2 pytest tests; keep `ruff check src/ tests/ eval/` clean; make small, focused commits.
- **Git stage branches:** `stage-1`, `stage-2`, `stage-3`, `stage-4` mark per-stage submission snapshots; `main` tracks the latest complete project.

## Layout

```
.github/workflows/ci.yml   # GitHub Actions CI (ruff + pytest + load_test --no-write)
data/docs/public/          # Customer-facing markdown docs (planted PII leak in faq.md)
data/docs/internal/        # Staff-only docs (Admin Agent only)
docs/architecture.md       # System diagrams, agent/server logic, deployment guide
eval/
  evaluate.py              # Stage 1 retrieval, guardrail & latency evaluation
  report.md                # Latest Stage 1 evaluation report
  load_test.py             # Stage 4 concurrent component & pipeline load tests
  load-report.md           # Latest Stage 4 load test report
src/parking_chatbot/
  config.py                # Shared paths, model names, env-backed URLs & tokens
  vectorstore.py           # Shared OpenAIEmbeddings + Milvus Lite factory
  ingest.py                # Markdown heading chunker + Milvus ingestion
  retrieval.py             # Access-filtered Milvus search + customer RAG tool
  database.py              # SQLite catalog (pricing, hours, availability) + SQL tools
  reservations.py          # Pydantic validation, SQLite bookings/watch list + booking tools
  guardrails.py            # Presidio + spaCy two-stage PII redaction
  agent.py                 # Stage 1 customer LLM + tool-calling loop
  admin_agent.py           # Stage 2 Admin Agent (internal docs, pre-checks, HTTP polling)
  admin_api.py             # Stage 2 FastAPI Admin Dashboard & REST API
  static/
    admin_dashboard.html   # Browser Admin Dashboard (approve/decline, live SQL editors)
  mcp_server.py            # Stage 3 secured FastAPI JSON-RPC 2.0 MCP server
  mcp_client.py            # Stage 3 MCP HTTP JSON-RPC 2.0 client
  graph.py                 # Stage 4 LangGraph StateGraph (`chatbot → admin_approval → mcp_recording`)
  cli.py                   # Terminal chat interface wired to LangGraph
tests/                     # Offline pytest unit & integration tests (one file per module)
```

## Architectural Decisions

- **OpenAI (`gpt-4o-mini` + `text-embedding-3-small`)** — single provider/key for chat and embeddings; ingest and retrieval share `config.py` + `vectorstore.py` so models can't drift.
- **Milvus Lite + Markdown heading chunking** — local file with zero Docker overhead and same `pymilvus` API as full Milvus; heading path prepended to every chunk so short sections keep context.
- **Static vs. dynamic split (Milvus + SQLite)** — policies live in Milvus, while prices/hours/availability/bookings live in SQLite behind predefined parameterized (`?`) tools to avoid SQL injection and schema hallucinations.
- **Tool-calling RAG (`search_parking_docs`)** — LLM skips retrieval on greetings/off-topic turns, routes across RAG + SQL tools in one loop, and hardcodes `access="public"` inside the tool.
- **Two-stage Presidio + spaCy guardrails** — scrubs `PERSON` + contact/financial PII from retrieved RAG chunks before the LLM sees them (catching the `faq.md` leak), plus a final output safety net on contact/financial PII so customer names in confirmations stay intact; uses an offline regex email recognizer to avoid `tldextract` HTTP calls.
- **Pydantic booking validation + SQLite persistence** — enforces SkyPark rules (names without `\n`/`|`, normalized plate, 1h–14d duration, ≤60d ahead) in code and feeds validation errors back to the LLM instead of crashing.
- **FastAPI Admin Dashboard & REST API (Stage 2)** — zero external bot/account setup for grading and CI, interactive browser dashboard + Swagger `/docs`, Bearer-token auth (`secrets.compare_digest`), and `TestClient` compatibility.
- **Secured FastAPI MCP server (Stage 3)** — JSON-RPC 2.0 Streamable HTTP (`initialize`, `tools/list`, `tools/call`), Bearer auth, fixed server-side file path (no path traversal), newline/pipe rejection (no log injection), `fcntl.flock` concurrency locking, and idempotent writes in `Name | Car Number | Reservation Period | Approval Time` format.
- **LangGraph `StateGraph` orchestration (Stage 4)** — explicitly coordinates `chatbot` → `admin_approval` → `mcp_recording` with conditional edges, `MemorySaver` session checkpointing, and `contextvars`-based booking capture.
