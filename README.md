# Parking Chatbot — SkyPark Central

An intelligent parking-reservation chatbot built with **Python 3.12**, **LangChain**, **Milvus Lite**, **SQLite**, **Microsoft Presidio**, and **FastAPI**.

## Features

### Stage 1 — RAG Chatbot, Dynamic SQL Tools & Guardrails
- **Static Knowledge Base (RAG):** Markdown docs split by heading (`#` / `##`), embedded with OpenAI `text-embedding-3-small`, and stored in local **Milvus Lite** (`data/milvus.db`) with `access` metadata filtering (`public` vs `internal`).
- **Dynamic Data (SQLite):** Live parking rates, operating hours, and space availability stored in SQLite (`data/parking.db`) and exposed via parameterized read-only LangChain tools (`get_pricing`, `get_operating_hours`, `check_availability`).
- **Interactive Reservation Collection:** Collects customer first name, surname, vehicle licence plate, and reservation period; validates SkyPark business rules with **Pydantic** (`ReservationRequest`) and persists `pending` bookings in SQLite.
- **Layered PII Guardrails:** Customer retrieval hardcodes `access="public"`, and **Microsoft Presidio + spaCy `en_core_web_sm`** scrubs PII from retrieved chunks and final replies.
- **Automated Evaluation:** `eval/evaluate.py` measures Recall@K, Precision@K, MRR, guardrail effectiveness, and latency (see [eval/report.md](eval/report.md)).

### Stage 2 — Human-in-the-Loop Admin Agent
- **Second LangChain Agent (`admin_agent.py`):** Triggered automatically when a customer submits a reservation. Runs automated SQLite pre-checks (5% drive-up capacity reserve, overlapping plate bookings, watch list) and reads internal approval procedures (`access="internal"`), then drafts a concise **Admin Review Brief** for a human administrator.
- **Admin Approval REST API (`admin_api.py`):** FastAPI server secured with Bearer-token authentication and interactive Swagger UI (`/docs`) where a human administrator lists pending requests and approves or rejects them.
- **Customer-Safe Feedback Loop:** The Admin Agent receives the human decision, updates SQLite, and returns a polite customer-safe response to the customer chatbot (never exposing internal watch-list details). Customers can also check booking status anytime via `check_reservation_status`.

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
EOF

# 3. Build the Milvus Lite vector index from data/docs/
uv run parking-ingest

# 4. Seed the SQLite database (pricing, hours, availability)
uv run parking-seed
```

## Usage

### Running with Human-in-the-Loop Admin Approval (2 terminals)

```bash
# Terminal 1: start the FastAPI Admin Approval portal
uv run parking-admin-api
# Open http://127.0.0.1:8001/docs and authorize with Bearer token `dev-admin-token`

# Terminal 2: start the customer chatbot
uv run parking-chatbot
```

When a customer confirms a reservation in Terminal 2, the Admin Agent drafts a review brief and posts it to `POST /requests`. Approve or decline it in Swagger UI (`POST /requests/{reservation_id}/decision`), and the customer chatbot immediately receives and relays the decision.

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
  config.py                # Shared paths, model names, and API settings
  vectorstore.py           # Milvus Lite + OpenAIEmbeddings factory
  ingest.py                # Markdown heading chunker + vector ingestion (`parking-ingest`)
  retrieval.py             # Access-filtered Milvus retrieval + `search_parking_docs` tool
  database.py              # SQLite schema, seed (`parking-seed`), and read-only SQL tools
  reservations.py          # Pydantic booking validation, SQLite persistence & status tool
  guardrails.py            # Microsoft Presidio + spaCy PII detection & redaction
  agent.py                 # Customer chatbot LLM + tool-calling loop
  admin_agent.py           # Stage 2 Admin Agent (internal docs, pre-checks, HITL escalation)
  admin_api.py             # Stage 2 FastAPI Admin Approval REST API (`parking-admin-api`)
  cli.py                   # Terminal chat interface (`parking-chatbot`)
tests/                     # pytest unit & integration tests (>= 2 tests per module)
```
