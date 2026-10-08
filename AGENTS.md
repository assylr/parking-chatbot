# Parking Chatbot

Chatbot for parking space reservations: answers questions via RAG, collects booking details, escalates to a human admin for approval, and records approved bookings through an MCP server. LangGraph orchestrates the whole pipeline.

Course project, also a CV piece. Full requirements: `tech-spec.md` (local only, gitignored).

## Stack

- Python 3.12, managed with uv (`uv_build` backend, src layout: `src/parking_chatbot/`)
- LangChain + LangGraph
- LLM provider: OpenAI (`langchain-openai`)
- Vector DB (static data): TBD — Milvus Lite suggested
- SQL DB (dynamic data: prices, hours, availability): TBD — SQLite suggested
- Admin channel (Stage 2): TBD — Telegram bot or REST API
- PII guardrails: TBD — Microsoft Presidio suggested

## Commands

- `uv sync` — install dependencies
- `uv add <pkg>` / `uv add --dev <pkg>` — add a dependency
- `uv run parking-chatbot` — run the app
- `uv run pytest` — run tests (not set up yet)

## Conventions

- Secrets live in `.env`, never committed.
- pytest, at least 2 tests per module (spec requirement).
- Small commits, one per working step.

## Roadmap

Stage 1 — RAG chatbot
- [x] M0 Setup: dependencies, `.env`, first commit
- [x] M1 Terminal chat loop calling the LLM (no RAG)
- [ ] M2 RAG over static docs stored in the vector DB
- [ ] M3 Dynamic data in SQL, exposed to the LLM as tools
- [ ] M4 Reservation collection: name, surname, car number, reservation period
- [ ] M5 PII guardrails + evaluation report (Recall@K, Precision, latency)

Stage 2 — Human-in-the-loop
- [ ] M6 Admin agent: send reservation request, receive approve/reject

Stage 3 — MCP
- [ ] M7 MCP server appends approved bookings to a file: `Name | Car Number | Reservation Period | Approval Time`; secured against unauthorized access

Stage 4 — Orchestration
- [ ] M8 LangGraph graph (chat → admin approval → recording), integration + load tests, architecture docs

Cross-cutting: GitHub Actions CI, README (setup, usage, structure).

## Decisions

Record each architectural decision with a one-line "why".

- **LLM provider: OpenAI** — already have API credit.
