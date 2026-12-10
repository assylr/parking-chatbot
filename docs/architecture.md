# SkyPark Central Parking Chatbot — Architecture & Deployment Guide

## 1. High-Level System Architecture

The system separates **static unstructured knowledge** (Milvus Lite vector DB) from **dynamic structured operational data** (SQLite), isolates customer-facing and staff-internal privileges across **two LangChain agents**, records approved bookings through a **secured MCP server**, and coordinates the entire lifecycle via a **LangGraph `StateGraph`**.

```mermaid
flowchart LR
    U[Customer CLI] --> G[LangGraph Orchestrator<br/>graph.py]

    subgraph Stage1["Stage 1: Customer Agent (access=public)"]
        G --> C[chatbot_node<br/>agent.py]
        C --> RAG[search_parking_docs<br/>retrieval.py]
        RAG --> M[(Milvus Lite<br/>data/milvus.db)]
        RAG --> PG1[Presidio + spaCy<br/>RAG Context Redactor]
        C --> SQL[Pricing / Hours / Availability<br/>database.py]
        SQL --> DB[(SQLite<br/>data/parking.db)]
        C --> RES[submit_reservation<br/>Pydantic Validation]
        RES --> DB
        C --> PG2[Presidio Output Safety Net]
    end

    subgraph Stage2["Stage 2: Human-in-the-Loop (access=internal)"]
        G -- "new pending booking" --> A[admin_approval_node<br/>admin_agent.py]
        A --> IRAG[search_internal_approval_docs]
        IRAG --> M
        A --> CHK[Pre-checks: 5% buffer,<br/>overlaps, watch list]
        CHK --> DB
        A -- "Bearer Auth HTTP" --> API[FastAPI Admin API<br/>:8001 /docs]
        H[Human Administrator] -- "Approve / Reject" --> API
        API --> DB
    end

    subgraph Stage3["Stage 3: Secured MCP Server"]
        G -- "status == approved" --> REC[mcp_recording_node<br/>mcp_client.py]
        REC -- "JSON-RPC 2.0 + Bearer Auth" --> MCP[FastAPI MCP Server<br/>:8002 /mcp]
        MCP -- "flock + idempotent append" --> LOG[(data/approved_reservations.txt)]
    end
```

## 2. LangGraph Orchestration Flow

`src/parking_chatbot/graph.py` compiles a stateful `StateGraph(ParkingGraphState)` backed by `MemorySaver` checkpointing (keyed by `thread_id` per user session):

```mermaid
stateDiagram-v2
    [*] --> chatbot
    chatbot --> [*]: No booking submitted (Q&A / greeting)
    chatbot --> admin_approval: Pending reservation created
    admin_approval --> [*]: Rejected or still pending
    admin_approval --> mcp_recording: Human admin approved
    mcp_recording --> [*]: Entry appended to ANPR log
```

### Shared State (`ParkingGraphState`)
- `messages` (`Annotated[list[BaseMessage], add_messages]`): full multi-turn conversation history preserved across turns via `MemorySaver`.
- `user_input` / `reply`: current user message and final customer-safe reply.
- `pending_reservation_id`: numeric ID captured via `capture_reservations_for_graph()` if `submit_reservation` ran during the turn.
- `admin_status` / `admin_brief`: human admin's decision (`approved` | `rejected` | `pending`) and Agent 2's review brief.
- `mcp_recorded` / `mcp_entry`: confirmation and exact log line written by the MCP server.

## 3. Agent & Server Logic

### Customer Agent (`agent.py`, `retrieval.py`, `database.py`, `reservations.py`, `guardrails.py`)
- **Tool-calling RAG:** LLM skips retrieval for greetings/off-topic prompts and routes static policy questions to `search_parking_docs`, dynamic rates/hours/availability to parameterized SQLite tools (`?` placeholders, no raw Text-to-SQL), and bookings to `submit_reservation`.
- **Pydantic Business Rules (`ReservationRequest`):** Normalizes licence plates, validates non-empty names, enforces SkyPark limits (`1h` minimum, `14d` maximum, `<= 60d` advance window), and returns human-readable errors to the LLM rather than crashing.
- **Layered PII Protection:**
  1. Only necessary docs are ingested; customer reservations are stored only in SQLite (never Milvus).
  2. `search_parking_docs` hardcodes `access="public"` so prompt injection cannot access `internal/` docs.
  3. **Microsoft Presidio + spaCy `en_core_web_sm`** scrubs `PERSON`, `PHONE_NUMBER`, `EMAIL_ADDRESS`, and financial PII from retrieved RAG chunks before the LLM sees them (catching the planted leak in `data/docs/public/faq.md`), plus an output safety net on contact/financial PII that preserves customer names in booking confirmations.

### Admin Agent & HITL API (`admin_agent.py`, `admin_api.py`)
- **Separate Privilege Boundary:** Agent 2 has its own toolset (`search_internal_approval_docs` with `access="internal"`, plus `run_reservation_prechecks`).
- **Deterministic Pre-Checks:** Checks SQLite for (a) 5% drive-up capacity buffer, (b) overlapping bookings on the same licence plate, and (c) internal `watch_list` matches.
- **FastAPI Admin Portal (`:8001`):** Serves an interactive **Admin Web Dashboard** at `/` (auto-refreshing pending queue with 1-click Approve/Decline, live SQLite editors for pricing, operating hours, availability, and watch list, plus a live ANPR log viewer) alongside Swagger UI at `/docs`. Protected with Bearer-token auth (`secrets.compare_digest`), returning `401` on invalid auth, `404` on unknown IDs, and `409 Conflict` against double decisions.
- **Information Barrier:** `format_customer_decision()` strips watch-list terminology so internal risk notes never leak to customers.

### Secured MCP Server (`mcp_server.py`, `mcp_client.py`)
- Implements **Model Context Protocol (JSON-RPC 2.0)** over HTTP (`POST /mcp`) supporting `initialize`, `tools/list`, and `tools/call`.
- Writes approved reservations in the ANPR format:
  `Name | Car Number | Reservation Period | Approval Time`
- **Security & Reliability Controls:**
  - Constant-time Bearer-token auth (`MCP_API_TOKEN`).
  - Fixed server-side file path (`data/approved_reservations.txt`) prevents path traversal.
  - Pydantic validator rejects `\r`, `\n`, and `|` to prevent log-line injection.
  - `fcntl.flock` exclusive/shared file locking prevents interleaving under concurrent writes.
  - Prefix-based deduplication ensures idempotent retries never write duplicate rows.

## 4. Setup & Deployment Guidelines

### Local Development (3 Services)

```bash
uv sync
uv run parking-ingest
uv run parking-seed

# Terminal 1 — Secured MCP Server (:8002)
uv run parking-mcp-server

# Terminal 2 — FastAPI Admin Approval API (:8001, Swagger UI at /docs)
uv run parking-admin-api

# Terminal 3 — LangGraph Customer Chatbot CLI
uv run parking-chatbot
```

### Environment Variables (`.env`)

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENAI_API_KEY` | Yes | — | OpenAI chat (`gpt-4o-mini`) and embeddings (`text-embedding-3-small`) |
| `ADMIN_API_URL` | No | `http://127.0.0.1:8001` | Base URL for Admin Approval REST API |
| `ADMIN_API_TOKEN` | Recommended | `dev-admin-token` | Bearer token for Admin API authentication |
| `MCP_SERVER_URL` | No | `http://127.0.0.1:8002` | Base URL for MCP recording server |
| `MCP_API_TOKEN` | Recommended | `dev-mcp-token` | Bearer token for MCP server authentication |

### Production Deployment Checklist
1. **Secrets & TLS:** Replace default dev tokens with high-entropy secrets from a secret manager and terminate HTTPS behind a reverse proxy (Nginx / Caddy / ALB).
2. **Database Scaling:** Swap SQLite (`data/parking.db`) for PostgreSQL (removing SQLite single-writer contention) and Milvus Lite (`data/milvus.db`) for Milvus Standalone/Cluster (same `pymilvus` client API via `MILVUS_URI`).
3. **Checkpointing Persistence:** Replace `MemorySaver` in `graph.py` with `langgraph-checkpoint-postgres` or `SqliteSaver` so conversation state survives process restarts.
4. **Process Supervision:** Run `admin_api` and `mcp_server` under multi-worker Uvicorn/Gunicorn containers with `/health` readiness probes.
