from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from parking_chatbot.mcp_server import create_mcp_app, read_reservation_lines

MCP_TOKEN = "mcp-secret-token"
AUTH = {"Authorization": f"Bearer {MCP_TOKEN}"}


def test_mcp_server_enforces_bearer_auth(tmp_path: Path) -> None:
    app = create_mcp_app(output_file=tmp_path / "approved.txt", api_token=MCP_TOKEN)
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    payload = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    assert client.post("/mcp", json=payload).status_code == 401
    assert (
        client.post(
            "/mcp", json=payload, headers={"Authorization": "Bearer wrong-token"}
        ).status_code
        == 401
    )

    # Regression: empty configured token must never grant access
    empty_client = TestClient(
        create_mcp_app(output_file=tmp_path / "empty.txt", api_token="")
    )
    assert (
        empty_client.post(
            "/mcp", json=payload, headers={"Authorization": "Bearer "}
        ).status_code
        == 401
    )

    # Regression: non-dict arguments return JSON-RPC -32602 instead of HTTP 500
    bad_args = client.post(
        "/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {"name": "record_approved_reservation", "arguments": ["bad"]},
        },
        headers=AUTH,
    )
    assert bad_args.status_code == 200
    assert bad_args.json()["error"]["code"] == -32602


def test_mcp_initialize_list_and_record_format(tmp_path: Path) -> None:
    out_file = tmp_path / "approved.txt"
    app = create_mcp_app(output_file=out_file, api_token=MCP_TOKEN)
    client = TestClient(app)

    init_resp = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        headers=AUTH,
    ).json()
    assert init_resp["result"]["serverInfo"]["name"] == "skypark-reservations-mcp"

    tools_resp = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        headers=AUTH,
    ).json()
    tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
    assert "record_approved_reservation" in tool_names

    call_payload = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {
            "name": "record_approved_reservation",
            "arguments": {
                "name": "Assyl Rakhmashev",
                "car_number": "777abc02",
                "reservation_period": "2026-12-18 10:00 to 2026-12-18 14:00",
                "approval_time": "2026-12-10 11:30:00",
            },
        },
    }
    first = client.post("/mcp", json=call_payload, headers=AUTH).json()["result"]
    assert first["isError"] is False
    assert first["structuredContent"]["written"] is True

    # Calling a second time is idempotent (no duplicate row)
    second = client.post("/mcp", json=call_payload, headers=AUTH).json()["result"]
    assert second["structuredContent"]["written"] is False

    lines = read_reservation_lines(out_file)
    assert lines == [
        "Assyl Rakhmashev | 777ABC02 | 2026-12-18 10:00 to 2026-12-18 14:00 | 2026-12-10 11:30:00"
    ]


def test_mcp_server_blocks_log_injection(tmp_path: Path) -> None:
    out_file = tmp_path / "approved.txt"
    app = create_mcp_app(output_file=out_file, api_token=MCP_TOKEN)
    client = TestClient(app)

    for malicious_name in ("Alice\nBob | FAKE | 2026 | now", "Alice | Admin"):
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "record_approved_reservation",
                    "arguments": {
                        "name": malicious_name,
                        "car_number": "AB12 CDE",
                        "reservation_period": "2026-12-18 10:00 to 2026-12-18 12:00",
                        "approval_time": "2026-12-10 11:30:00",
                    },
                },
            },
            headers=AUTH,
        ).json()
        assert resp["result"]["isError"] is True
        assert "newline or '|'" in resp["result"]["content"][0]["text"]

    assert not out_file.exists()


def test_mcp_server_handles_concurrent_writes_safely(tmp_path: Path) -> None:
    out_file = tmp_path / "approved.txt"
    app = create_mcp_app(output_file=out_file, api_token=MCP_TOKEN)
    client = TestClient(app)

    def write_one(i: int) -> None:
        resp = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": i,
                "method": "tools/call",
                "params": {
                    "name": "record_approved_reservation",
                    "arguments": {
                        "name": f"Driver {i}",
                        "car_number": f"CAR {i:03d}",
                        "reservation_period": "2026-12-19 09:00 to 2026-12-19 12:00",
                        "approval_time": "2026-12-10 12:00:00",
                    },
                },
            },
            headers=AUTH,
        )
        assert resp.status_code == 200
        assert resp.json()["result"]["isError"] is False

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write_one, range(20)))

    lines = read_reservation_lines(out_file)
    assert len(lines) == 20
    assert all(line.count(" | ") == 3 for line in lines)
