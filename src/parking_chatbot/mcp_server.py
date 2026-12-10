"""Secured FastAPI MCP (Model Context Protocol, JSON-RPC 2.0) server.

Exposes MCP tools over Streamable HTTP (`POST /mcp`) for recording approved
parking reservations in the required ANPR log format:
    Name | Car Number | Reservation Period | Approval Time

Security & reliability guarantees:
- Bearer-token authentication with constant-time comparison (`secrets.compare_digest`).
- Fixed server-side storage path (clients cannot supply file paths — no path traversal).
- Input validation and delimiter/newline sanitization (prevents log-line injection).
- Advisory file locking (`fcntl.flock`) + idempotent deduplication for safe concurrency.
"""

import fcntl
import re
import secrets
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, ValidationError, field_validator

from parking_chatbot.config import (
    APPROVED_RESERVATIONS_FILE,
    MCP_SERVER_HOST,
    MCP_SERVER_PORT,
    get_mcp_api_token,
)

MCP_PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "skypark-reservations-mcp", "version": "1.0.0"}

FORBIDDEN_LOG_CHARS = re.compile(r"[\r\n|]+")


class ApprovedReservationRecord(BaseModel):
    """Validated arguments for the `record_approved_reservation` MCP tool."""

    name: str = Field(..., min_length=1, max_length=120)
    car_number: str = Field(..., min_length=2, max_length=20)
    reservation_period: str = Field(..., min_length=5, max_length=100)
    approval_time: str = Field(
        default_factory=lambda: datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S"),
        min_length=5,
        max_length=40,
    )

    @field_validator("name", "car_number", "reservation_period", "approval_time")
    @classmethod
    def sanitize_log_field(cls, value: str) -> str:
        # Prevent newline or pipe (`|`) injection from forging extra log entries
        if FORBIDDEN_LOG_CHARS.search(value):
            raise ValueError("field must not contain newline or '|' characters")
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("field must not be empty")
        return cleaned

    @field_validator("car_number")
    @classmethod
    def uppercase_plate(cls, value: str) -> str:
        return re.sub(r"\s+", " ", value.upper())

    def to_log_line(self) -> str:
        return (
            f"{self.name} | {self.car_number} | "
            f"{self.reservation_period} | {self.approval_time}"
        )

    def dedup_prefix(self) -> str:
        return f"{self.name} | {self.car_number} | {self.reservation_period} |"


class JsonRpcRequest(BaseModel):
    jsonrpc: str = "2.0"
    id: int | str | None = None
    method: str
    params: dict[str, Any] = Field(default_factory=dict)


MCP_TOOL_DEFINITIONS = [
    {
        "name": "record_approved_reservation",
        "description": (
            "Append an administrator-approved parking reservation to the secure "
            "reservations log in the format: "
            "Name | Car Number | Reservation Period | Approval Time."
        ),
        "inputSchema": ApprovedReservationRecord.model_json_schema(),
    },
    {
        "name": "list_recorded_reservations",
        "description": "Read all recorded approved reservation entries from the log file.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
    },
]


def append_reservation_line(
    record: ApprovedReservationRecord,
    output_file: Path = APPROVED_RESERVATIONS_FILE,
) -> tuple[str, bool]:
    """Thread/process-safe, idempotent append to the approved reservations text file.

    Returns `(log_line, was_written)` where `was_written` is False if an identical
    booking (same name, car number, and period) was already recorded.
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)
    line = record.to_log_line()
    prefix = record.dedup_prefix()

    with output_file.open("a+", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.seek(0)
            existing_lines = [entry.rstrip("\n") for entry in fh]
            for existing in existing_lines:
                if existing.startswith(prefix):
                    return existing, False
            fh.write(f"{line}\n")
            fh.flush()
            return line, True
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def read_reservation_lines(output_file: Path = APPROVED_RESERVATIONS_FILE) -> list[str]:
    """Read all non-empty recorded reservation lines with a shared file lock."""
    if not output_file.exists():
        return []
    with output_file.open("r", encoding="utf-8") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            return [line.rstrip("\n") for line in fh if line.strip()]
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _rpc_result(req_id: int | str | None, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(
    req_id: int | str | None, code: int, message: str
) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}


def create_mcp_app(
    output_file: Path = APPROVED_RESERVATIONS_FILE,
    api_token: str | None = None,
) -> FastAPI:
    """Create the secured FastAPI MCP server app."""
    app = FastAPI(
        title="SkyPark Central — Reservations MCP Server",
        description=(
            "Secured Model Context Protocol (JSON-RPC 2.0) server that appends "
            "approved parking reservations to persistent storage."
        ),
        version="1.0.0",
    )
    bearer_scheme = HTTPBearer(auto_error=False)

    def require_mcp_token(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    ) -> None:
        expected = api_token if api_token is not None else get_mcp_api_token()
        if not expected or creds is None or not secrets.compare_digest(creds.credentials, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing MCP Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "server": SERVER_INFO["name"]}

    @app.post("/mcp", dependencies=[Depends(require_mcp_token)])
    def mcp_endpoint(request: JsonRpcRequest) -> dict[str, Any]:
        if request.jsonrpc != "2.0":
            return _rpc_error(request.id, -32600, "Only JSON-RPC 2.0 is supported.")

        if request.method == "initialize":
            return _rpc_result(
                request.id,
                {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            )

        if request.method == "tools/list":
            return _rpc_result(request.id, {"tools": MCP_TOOL_DEFINITIONS})

        if request.method == "tools/call":
            tool_name = request.params.get("name")
            arguments = request.params.get("arguments")
            if arguments is None:
                arguments = {}
            if not isinstance(arguments, dict):
                return _rpc_error(
                    request.id, -32602, "Tool 'arguments' must be a JSON object."
                )

            if tool_name == "record_approved_reservation":
                try:
                    record = ApprovedReservationRecord(**arguments)
                except ValidationError as exc:
                    return _rpc_result(
                        request.id,
                        {
                            "isError": True,
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Validation error: {exc.errors()[0]['msg']}",
                                }
                            ],
                        },
                    )
                line, written = append_reservation_line(record, output_file=output_file)
                verb = "Recorded" if written else "Already recorded"
                return _rpc_result(
                    request.id,
                    {
                        "isError": False,
                        "content": [{"type": "text", "text": f"{verb}: {line}"}],
                        "structuredContent": {
                            "entry": line,
                            "written": written,
                        },
                    },
                )

            if tool_name == "list_recorded_reservations":
                entries = read_reservation_lines(output_file=output_file)
                text = "\n".join(entries) if entries else "No reservations recorded yet."
                return _rpc_result(
                    request.id,
                    {
                        "isError": False,
                        "content": [{"type": "text", "text": text}],
                        "structuredContent": {"entries": entries, "count": len(entries)},
                    },
                )

            return _rpc_error(request.id, -32602, f"Unknown MCP tool: {tool_name!r}")

        return _rpc_error(request.id, -32601, f"Method not found: {request.method!r}")

    return app


def main() -> None:
    """Start the secured MCP server (`uv run parking-mcp-server`)."""
    load_dotenv()
    token = get_mcp_api_token()
    print(f"Starting Reservations MCP Server at http://{MCP_SERVER_HOST}:{MCP_SERVER_PORT}/mcp")
    print(f"Output file: {APPROVED_RESERVATIONS_FILE}")
    print(f"Bearer token: {token}")
    uvicorn.run(create_mcp_app(), host=MCP_SERVER_HOST, port=MCP_SERVER_PORT)


if __name__ == "__main__":
    main()
