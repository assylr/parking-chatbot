"""HTTP JSON-RPC 2.0 client for the SkyPark Central Reservations MCP server."""

from datetime import UTC, datetime
from typing import Any

import httpx

from parking_chatbot.config import get_mcp_api_token, get_mcp_server_url


class MCPClientError(RuntimeError):
    """Raised when the MCP server returns a JSON-RPC or tool error."""


class MCPReservationClient:
    """Client for calling MCP tools on `mcp_server.py` over Streamable HTTP."""

    def __init__(
        self,
        base_url: str | None = None,
        api_token: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or get_mcp_server_url()).rstrip("/")
        self.api_token = api_token if api_token is not None else get_mcp_api_token()
        self._external_client = http_client
        self._req_id = 0

    @property
    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }

    def _call_rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        payload = {
            "jsonrpc": "2.0",
            "id": self._req_id,
            "method": method,
            "params": params or {},
        }
        if self._external_client is not None:
            resp = self._external_client.post("/mcp", json=payload, headers=self._headers)
            resp.raise_for_status()
            body = resp.json()
        else:
            with httpx.Client(base_url=self.base_url, timeout=5.0) as client:
                resp = client.post("/mcp", json=payload, headers=self._headers)
                resp.raise_for_status()
                body = resp.json()

        if "error" in body:
            err = body["error"]
            raise MCPClientError(f"MCP error {err.get('code')}: {err.get('message')}")
        return body["result"]

    def initialize(self) -> dict[str, Any]:
        return self._call_rpc("initialize")

    def list_tools(self) -> list[dict[str, Any]]:
        return self._call_rpc("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = self._call_rpc(
            "tools/call",
            {"name": name, "arguments": arguments or {}},
        )
        if result.get("isError"):
            text = result.get("content", [{}])[0].get("text", "Unknown MCP tool error")
            raise MCPClientError(text)
        return result

    def record_approved_reservation(
        self,
        name: str,
        car_number: str,
        reservation_period: str,
        approval_time: str | None = None,
    ) -> dict[str, Any]:
        timestamp = approval_time or datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M:%S")
        return self.call_tool(
            "record_approved_reservation",
            {
                "name": name,
                "car_number": car_number,
                "reservation_period": reservation_period,
                "approval_time": timestamp,
            },
        )

    def list_recorded_reservations(self) -> list[str]:
        result = self.call_tool("list_recorded_reservations")
        return result.get("structuredContent", {}).get("entries", [])


def record_reservation_via_mcp(
    row: dict[str, Any],
    client: MCPReservationClient | None = None,
) -> tuple[bool, str]:
    """Send an approved reservation row to the MCP server for persistent file logging.

    Returns `(success, message)` without raising if the MCP server is temporarily offline.
    """
    mcp = client or MCPReservationClient()
    full_name = f"{row['first_name']} {row['surname']}"
    period = f"{row['start_time']} to {row['end_time']}"
    approval_time = row.get("decided_at") or datetime.now(tz=UTC).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    try:
        result = mcp.record_approved_reservation(
            name=full_name,
            car_number=row["car_number"],
            reservation_period=period,
            approval_time=approval_time,
        )
        entry = result.get("structuredContent", {}).get("entry", "")
        return True, entry or result["content"][0]["text"]
    except (httpx.HTTPError, MCPClientError) as exc:
        return False, f"MCP recording skipped/failed: {exc}"
