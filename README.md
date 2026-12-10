# Parking Chatbot — SkyPark Central

An intelligent parking-reservation chatbot built with **Python 3.12**, **LangChain**, **Milvus Lite**, **SQLite**, **Microsoft Presidio**, **FastAPI**, and a secured **MCP (Model Context Protocol)** server.

## Features

### Stage 1 — RAG Chatbot, Dynamic SQL Tools & Guardrails
- **Static Knowledge Base (RAG):** Markdown docs split by heading (`#` / `##`), embedded with OpenAI `text-embedding-3-small`, and stored in local **Milvus Lite** (`data/milvus.db`) with `access` metadata filtering (`public` vs `internal`).
- **Dynamic Data (SQLite):** Live parking rates, operating hours, and space availability stored in SQLite (`data/parking.db`) and exposed via parameterized read-only LangChain tools (`get_pricing`, `get_operating_hours`, `check_availability`).
- **Interactive Reservation Collection:** Collects customer first name, surname, vehicle licence plate, and reservation period; validates SkyPark business rules with **Pydantic** (`ReservationRequest`) and persists `pending` bookings in SQLite.
- **Layered PII Guardrails:** Customer retrieval hardcodes `access="public"`, and **Microsoft Presidio + spaCy `en_core_web_sm`** scrubs PII from retrieved chunks and final replies.
- **Automated Evaluation:** `eval/evaluate.py` measures Recall@K, Precision@K, MRR, guardrail effectiveness, and latency (see [eval/report.md](eval/report.md)).

### Stage 2 — Human-in-the-Loop Admin Agent
- **Second LangChain Agent (`admin_agent.py`):** Runs SQLite pre-checks (5% drive-up capacity reserve, overlapping plate bookings, watch list) and reads internal approval procedures (`access="internal"`), then drafts a concise **Admin Review Brief** for a human administrator.
- **Admin Approval REST API (`admin_api.py`):** FastAPI server secured with Bearer-token authentication and interactive Swagger UI (`/docs`).
- **Customer-Safe Feedback Loop:** Returns polite approve/decline messages to the customer without leaking internal watch-list notes.

### Stage 3 — Secured MCP Server for Approved Reservations
- **FastAPI MCP Server (`mcp_server.py`):** Implements the **Model Context Protocol (JSON-RPC 2.0)** over HTTP (`POST /mcp` supporting `initialize`, `tools/list`, and `tools/call`) with tools `record_approved_reservation` and `list_recorded_reservations`.
- **ANPR Log Format:** Appends each approved reservation to `data/approved_reservations.txt` in the exact format:
  `Name | Car Number | Reservation Period | Approval Time`
- **Security & Reliability:** Bearer-token auth (`secrets.compare_digest`), fixed server-side output path (blocks path traversal), newline/pipe validation (blocks log-line injection), `fcntl.flock` advisory file locking for concurrent writes, and idempotent deduplication.
- **Automatic Integration:** Once the human admin approves a booking, the Admin Agent / Admin API calls `MCPReservationClient` (`mcp_client.py`) to persist the approved entry automatically.

## Setup

### Prerequisites
- Python 3.12+
- [uv](https://docs.astral.sh/uv/)
- An OpenAI API key

### Install & Initialize

```bash
# 1. Install dependencies (includes spaCy en_core_web_sm)
uv sync

# 2. Configure environment
cat <<EOF > .env
OPENAI_API_KEY=sk-...
ADMIN_API_TOKEN=dev-admin-token
MCP_API_TOKEN=dev-mcp-token
EOF

# 3. Build the Milvus Lite vector index from data/docs/
uv run parking-ingest

# 4. Seed the SQLite database (pricing, hours, availability)
uv run parking-seed
```

## Usage

### Running the Full Stage 3 Pipeline (3 terminals)

```bash
# Terminal 1: start the secured MCP reservations recording server (port 8002)
uv run parking-mcp-server

# Terminal 2: start the FastAPI Admin Approval portal (port 8001)
uv run parking-admin-api
# Open http://127.0.0.1:8001/docs and authorize with Bearer token `dev-admin-token`

# Terminal 3: start the customer chatbot
uv run parking-chatbot
```

When a customer books a space and the human admin approves it in Swagger UI, the entry is automatically appended via MCP to `data/approved_reservations.txt`.

### Tests, Lint & Evaluation

```bash
# Run automated tests (offline, no API calls)
uv run pytest

# Run the linter
uv run ruff check src/ tests/

# Run the Stage 1 evaluation suite (writes eval/report.md)
uv run python eval/evaluate.py
```

## Project Structure

```
data/docs/public/          # Customer-facing markdown docs (includes planted PII test case in faq.md)
data/docs/internal/        # Staff-only docs (accessible only to Admin Agent)
eval/
  evaluate.py              # Automated RAG, guardrail, and latency benchmark
  report.md                # Latest Stage 1 evaluation report
src/parking_chatbot/
  config.py                # Shared paths, model names, and API/MCP settings
  vectorstore.py           # Milvus Lite + OpenAIEmbeddings factory
  ingest.py                # Markdown heading chunker + vector ingestion (`parking-ingest`)
  retrieval.py             # Access-filtered Milvus retrieval + `search_parking_docs` tool
  database.py              # SQLite schema, seed (`parking-seed`), and read-only SQL tools
  reservations.py          # Pydantic booking validation, SQLite persistence & status tool
  guardrails.py            # Microsoft Presidio + spaCy PII detection & redaction
  agent.py                 # Customer chatbot LLM + tool-calling loop
  admin_agent.py           # Stage 2 Admin Agent (internal docs, pre-checks, HITL escalation)
  admin_api.py             # Stage 2 FastAPI Admin Approval REST API (`parking-admin-api`)
  mcp_server.py            # Stage 3 Secured FastAPI MCP JSON-RPC 2.0 server (`parking-mcp-server`)
  mcp_client.py            # Stage 3 MCP HTTP JSON-RPC 2.0 client
  cli.py                   # Terminal chat interface (`parking-chatbot`)
tests/                     # pytest unit & integration tests (>= 2 tests per module)
```
