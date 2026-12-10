# Parking Chatbot — SkyPark Central

An end-to-end intelligent parking space reservation chatbot built with **Python 3.12**, **LangChain**, **LangGraph**, **Milvus Lite**, **SQLite**, **Microsoft Presidio**, **FastAPI**, and a secured **MCP (Model Context Protocol)** server.

## Overview (All 4 Stages)

| Stage | Branch | What It Delivers |
|---|---|---|
| **Stage 1** | `stage-1` | Tool-calling RAG over static docs (Milvus Lite), dynamic SQLite tools (prices, hours, availability), Pydantic reservation collection, Presidio + spaCy PII guardrails, and Stage 1 evaluation report |
| **Stage 2** | `stage-2` | Human-in-the-loop **Admin Agent** (`access="internal"` docs + 5% capacity/overlap/watch-list pre-checks) and Bearer-secured **FastAPI Admin Approval API** (`/docs` Swagger UI) |
| **Stage 3** | `stage-3` | Secured **FastAPI MCP Server** (JSON-RPC 2.0) appending approved bookings (`Name \| Car Number \| Reservation Period \| Approval Time`) with auth, log-injection protection, file locking, and idempotency |
| **Stage 4** | `stage-4` / `main` | Unified **LangGraph `StateGraph`** orchestration (`chatbot` → `admin_approval` → `mcp_recording`), full integration & concurrent load tests, architecture docs, and GitHub Actions CI |

For detailed diagrams, agent/server internals, and production deployment guidance, see **[docs/architecture.md](docs/architecture.md)**.

## Quickstart

### Prerequisites
- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key

### 1. Install & Configure

```bash
# Install all dependencies (including spaCy en_core_web_sm)
uv sync

# Create .env (never committed)
cat <<EOF > .env
OPENAI_API_KEY=sk-...
ADMIN_API_TOKEN=dev-admin-token
MCP_API_TOKEN=dev-mcp-token
EOF

# Build the Milvus Lite vector index from data/docs/
uv run parking-ingest

# Seed the SQLite database (pricing, hours, availability, watch list)
uv run parking-seed
```

### 2. Run the Complete Orchestrated System (3 Terminals)

```bash
# Terminal 1: Start the secured MCP recording server (port 8002)
uv run parking-mcp-server

# Terminal 2: Start the FastAPI Admin Dashboard & Approval portal (port 8001)
uv run parking-admin-api
# Open http://127.0.0.1:8001/ for the Admin Dashboard (token: dev-admin-token)
# Swagger API docs also available at http://127.0.0.1:8001/docs

# Terminal 3: Start the LangGraph-orchestrated customer chatbot
uv run parking-chatbot
```

**End-to-end demo flow:**
1. Ask static & dynamic questions (`"Can I park a van, and how much does an EV space cost?"`).
2. Test PII guardrails (`"Who do I contact at SkyPark Central if something goes wrong at night?"` — recommends emergency intercom while blocking the planted leak in `data/docs/public/faq.md`).
3. Make a reservation (`"I want to book an EV space tomorrow 10:00 to 14:00"`) → provide name, surname, plate, and confirm.
4. LangGraph automatically runs `admin_approval` → open the Admin Dashboard at `http://127.0.0.1:8001/` → review the Admin Agent's brief and click **Approve** (or **Decline**). You can also live-edit pricing, operating hours, availability, and the watch list from the dashboard.
5. LangGraph automatically triggers `mcp_recording` → inspect `data/approved_reservations.txt` to see the ANPR entry (`Name | Car Number | Reservation Period | Approval Time`).

## Testing, Linting & Benchmarks

```bash
# Automated unit & integration tests (53 tests, offline, zero API cost)
uv run pytest -v

# Linting
uv run ruff check src/ tests/ eval/

# Stage 1 RAG, guardrail & live latency evaluation (writes eval/report.md)
uv run python eval/evaluate.py

# Stage 4 concurrent component & pipeline load tests (writes eval/load-report.md)
uv run python eval/load_test.py
```

### Benchmark Highlights

- **Retrieval & Guardrails** ([eval/report.md](eval/report.md)): **98.1% Recall@3**, **94.4% Precision@1**, **0.972 MRR**, **0 / 4** internal leaks, **100%** planted PII blocked (**0** false positives), **3.8 ms** mean guardrail overhead.
- **Concurrent Load Tests** ([eval/load-report.md](eval/load-report.md)): **0 errors** across all components — **301 req/s** chatbot orchestration, **192 req/s** Admin API, **641 req/s** MCP server (100/100 intact lines under 10-thread `flock`), **56.5 req/s** full LangGraph pipeline.

## Project Structure

```
.github/workflows/ci.yml   # GitHub Actions CI (ruff + pytest + load test check)
data/docs/public/          # Customer-facing markdown docs (planted PII test in faq.md)
data/docs/internal/        # Staff-only docs (accessible only to Admin Agent)
docs/architecture.md       # System architecture, Mermaid diagrams, deployment guide
eval/
  evaluate.py              # Stage 1 automated RAG, guardrail, and latency benchmark
  report.md                # Stage 1 evaluation report
  load_test.py             # Stage 4 concurrent component & pipeline load test suite
  load-report.md           # Stage 4 load test report
src/parking_chatbot/
  config.py                # Shared paths, model names, and API/MCP settings
  vectorstore.py           # Milvus Lite + OpenAIEmbeddings factory
  ingest.py                # Markdown heading chunker + vector ingestion (`parking-ingest`)
  retrieval.py             # Access-filtered Milvus retrieval + `search_parking_docs` tool
  database.py              # SQLite schema, seed (`parking-seed`), and read-only SQL tools
  reservations.py          # Pydantic booking validation, SQLite persistence & status tool
  guardrails.py            # Microsoft Presidio + spaCy PII detection & redaction
  agent.py                 # Stage 1 customer chatbot LLM + tool-calling loop
  admin_agent.py           # Stage 2 Admin Agent (internal docs, pre-checks, HITL client)
  admin_api.py             # Stage 2 FastAPI Admin Dashboard & REST API (`parking-admin-api`)
  static/
    admin_dashboard.html   # Browser Admin Dashboard (approve/decline, live pricing/hours/watch list)
  mcp_server.py            # Stage 3 Secured FastAPI MCP server (`parking-mcp-server`)
  mcp_client.py            # Stage 3 MCP JSON-RPC 2.0 HTTP client
  graph.py                 # Stage 4 LangGraph StateGraph orchestrating all stages
  cli.py                   # Terminal chat interface wired to LangGraph (`parking-chatbot`)
tests/                     # 53 pytest unit & integration tests (>= 2 tests per module)
```
