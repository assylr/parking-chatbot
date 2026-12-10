# Stage 4 Load Test Report — SkyPark Central Pipeline

**Run date:** 2026-12-10 11:26 UTC  
**Method:** Concurrent `ThreadPoolExecutor` benchmarks across isolated SQLite/file stores testing every component of the LangGraph pipeline (local stub LLMs used to measure orchestration, DB, HTTP, guardrail, and file-locking performance without OpenAI rate limits; live OpenAI latency is reported separately in [report.md](report.md)).

## Results Summary

| Component | Requests | Workers | Errors | Throughput | Mean | p50 | p95 | p99 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Chatbot Dialogue (LangGraph + SQLite + Presidio) | 60 | 8 | 0 | **301.1 req/s** | 26.0 ms | 26.3 ms | 32.5 ms | 33.4 ms |
| Admin Approval REST API (submit + decide + poll) | 50 | 8 | 0 | **191.8 req/s** | 38.8 ms | 30.4 ms | 76.0 ms | 214.0 ms |
| MCP Recording Server (JSON-RPC + flock file write) | 100 | 10 | 0 | **641.4 req/s** | 15.1 ms | 12.4 ms | 43.7 ms | 45.9 ms |
| Full LangGraph Pipeline (chat → admin → MCP) | 20 | 5 | 0 | **56.5 req/s** | 84.5 ms | 88.9 ms | 104.8 ms | 165.6 ms |

## Component Notes

- **Chatbot Dialogue (LangGraph + SQLite + Presidio):** Local LLM stub isolates orchestration, SQLite, and Presidio overhead.
- **Admin Approval REST API (submit + decide + poll):** 3 HTTP requests per cycle (150 total HTTP calls) against SQLite.
- **MCP Recording Server (JSON-RPC + flock file write):** Verified 100/100 intact ANPR lines under 10-thread locking.
- **Full LangGraph Pipeline (chat → admin → MCP):** All 20 end-to-end bookings approved and recorded via MCP.

## Key Observations

1. **Zero errors & 100% file integrity under concurrency:** All 100 concurrent MCP writes produced exactly 100 intact `Name | Car Number | Reservation Period | Approval Time` rows with zero interleaving thanks to `fcntl.flock`.
2. **Local orchestration overhead is negligible:** LangGraph + SQLite + Presidio + FastAPI + MCP add only tens of milliseconds per request; end-to-end user-perceived latency (~2.3 s, see `eval/report.md`) remains bounded by OpenAI API calls.
3. **Scaling bottleneck if deployed to production:** SQLite write locking (`database is locked` under heavy write contention) would be the first local bottleneck; migrating SQLite → PostgreSQL and Milvus Lite → Milvus Standalone is drop-in without changing agent or graph logic.
