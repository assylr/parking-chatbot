import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from parking_chatbot import admin_agent, database
from parking_chatbot.admin_api import create_admin_app
from parking_chatbot.mcp_client import MCPClientError, MCPReservationClient
from parking_chatbot.mcp_server import create_mcp_app, read_reservation_lines
from parking_chatbot.reservations import ReservationRequest, save_reservation


class FakeAdminLLM:
    def invoke(self, _messages: list[BaseMessage]) -> AIMessage:
        return AIMessage(content="All checks passed. Recommendation: APPROVE.")


def test_mcp_client_initialize_record_and_list(tmp_path: Path) -> None:
    out_file = tmp_path / "approved.txt"
    mcp_app = create_mcp_app(output_file=out_file, api_token="tok-123")
    client = MCPReservationClient(api_token="tok-123", http_client=TestClient(mcp_app))

    assert client.initialize()["protocolVersion"] == "2024-11-05"
    assert len(client.list_tools()) == 2

    client.record_approved_reservation(
        name="Alice Smith",
        car_number="ab12 cde",
        reservation_period="2026-12-20 08:00 to 2026-12-20 12:00",
        approval_time="2026-12-10 12:00:00",
    )
    entries = client.list_recorded_reservations()
    assert entries == [
        "Alice Smith | AB12 CDE | 2026-12-20 08:00 to 2026-12-20 12:00 | 2026-12-10 12:00:00"
    ]

    with pytest.raises(MCPClientError):
        client.call_tool("nonexistent_tool")


def test_admin_approval_triggers_mcp_recording_without_duplicates(tmp_path: Path) -> None:
    db_path = tmp_path / "stage3.db"
    out_file = tmp_path / "approved.txt"
    database.init_db(db_path)

    mcp_app = create_mcp_app(output_file=out_file, api_token="mcp-tok")
    mcp_client = MCPReservationClient(api_token="mcp-tok", http_client=TestClient(mcp_app))

    admin_app = create_admin_app(
        db_path=db_path, api_token="adm-tok", mcp_client=mcp_client
    )
    admin_test_client = TestClient(admin_app)
    api_client = admin_agent.AdminAPIClient(
        api_token="adm-tok", http_client=admin_test_client
    )

    req = ReservationRequest(
        first_name="Assyl",
        surname="Rakhmashev",
        car_number="777ABC02",
        start_time=datetime(2026, 12, 22, 10, 0, tzinfo=UTC),
        end_time=datetime(2026, 12, 22, 14, 0, tzinfo=UTC),
        space_type="ev",
    )
    res_id = save_reservation(req, db_path=db_path)["id"]

    def approve() -> None:
        admin_test_client.post(
            f"/requests/{res_id}/decision",
            json={"decision": "approved", "reason": "Enjoy SkyPark!"},
            headers={"Authorization": "Bearer adm-tok"},
        )

    timer = threading.Timer(0.1, approve)
    timer.start()
    try:
        result = admin_agent.escalate_reservation(
            reservation_id=res_id,
            llm=FakeAdminLLM(),
            api_client=api_client,
            mcp_client=mcp_client,
            db_path=db_path,
            wait_timeout=2.0,
            poll_interval=0.05,
        )
    finally:
        timer.cancel()

    assert result.status == "approved"
    assert result.recorded_via_mcp is True
    lines = read_reservation_lines(out_file)
    assert len(lines) == 1
    assert lines[0].startswith(
        "Assyl Rakhmashev | 777ABC02 | 2026-12-22 10:00 to 2026-12-22 14:00 | "
    )
