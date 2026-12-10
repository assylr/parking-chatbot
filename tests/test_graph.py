import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from parking_chatbot import admin_agent, database, graph, reservations
from parking_chatbot.admin_api import create_admin_app
from parking_chatbot.mcp_client import MCPReservationClient
from parking_chatbot.mcp_server import create_mcp_app, read_reservation_lines


class ScriptedLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.invocations: list[list[BaseMessage]] = []

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.invocations.append(list(messages))
        return self._responses.pop(0)


def test_graph_qa_turn_skips_admin_and_preserves_thread_history() -> None:
    customer_llm = ScriptedLLM(
        [
            AIMessage(content="Hello! Welcome to SkyPark Central."),
            AIMessage(content="We have 24 EV chargers on L2."),
        ]
    )
    compiled = graph.build_parking_graph(customer_llm=customer_llm)

    turn1 = graph.run_graph_turn(compiled, "Hi", thread_id="session-1")
    assert turn1["reply"] == "Hello! Welcome to SkyPark Central."
    assert turn1["pending_reservation_id"] is None
    assert turn1["admin_status"] is None
    assert turn1["mcp_recorded"] is False

    turn2 = graph.run_graph_turn(compiled, "Do you have EV charging?", thread_id="session-1")
    assert turn2["reply"] == "We have 24 EV chargers on L2."
    # Checkpointer preserved Turn 1 messages into Turn 2
    assert len(customer_llm.invocations[1]) > len(customer_llm.invocations[0])


def test_graph_full_pipeline_approved_records_via_mcp(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "pipeline.db"
    out_file = tmp_path / "approved.txt"
    database.init_db(db_path)

    orig_save = reservations.save_reservation
    monkeypatch.setattr(
        reservations, "save_reservation", lambda req: orig_save(req, db_path=db_path)
    )
    orig_eval = admin_agent.evaluate_reservation_checks
    monkeypatch.setattr(
        admin_agent, "evaluate_reservation_checks", lambda rid: orig_eval(rid, db_path=db_path)
    )

    mcp_app = create_mcp_app(output_file=out_file, api_token="mcp-tok")
    mcp_client = MCPReservationClient(api_token="mcp-tok", http_client=TestClient(mcp_app))

    admin_app = create_admin_app(db_path=db_path, api_token="adm-tok")
    admin_test_client = TestClient(admin_app)
    admin_api_client = admin_agent.AdminAPIClient(
        api_token="adm-tok", http_client=admin_test_client
    )

    future_start = (datetime.now(tz=UTC) + timedelta(days=3)).strftime("%Y-%m-%d 09:00")
    future_end = (datetime.now(tz=UTC) + timedelta(days=3)).strftime("%Y-%m-%d 13:00")

    customer_llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_reservation",
                        "args": {
                            "first_name": "Assyl",
                            "surname": "Rakhmashev",
                            "car_number": "777abc02",
                            "start_time": future_start,
                            "end_time": future_end,
                            "space_type": "ev",
                        },
                        "id": "call_book",
                    }
                ],
            ),
            AIMessage(content="Submitted your reservation request for review."),
        ]
    )
    admin_llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "run_reservation_prechecks",
                        "args": {"reservation_id": 1},
                        "id": "call_check",
                    }
                ],
            ),
            AIMessage(content="RES-0001 passes all checks. Recommendation: APPROVE."),
        ]
    )

    compiled = graph.build_parking_graph(
        customer_llm=customer_llm,
        admin_llm=admin_llm,
        admin_api_client=admin_api_client,
        mcp_client=mcp_client,
        db_path=db_path,
        admin_wait_timeout=2.0,
        admin_poll_interval=0.05,
    )

    def human_approves() -> None:
        admin_test_client.post(
            "/requests/1/decision",
            json={"decision": "approved", "reason": "Confirmed on Level 2."},
            headers={"Authorization": "Bearer adm-tok"},
        )

    timer = threading.Timer(0.15, human_approves)
    timer.start()
    try:
        result = graph.run_graph_turn(compiled, "Book my EV space please.", thread_id="s-ok")
    finally:
        timer.cancel()

    assert result["pending_reservation_id"] == 1
    assert result["admin_status"] == "approved"
    assert result["mcp_recorded"] is True
    assert "APPROVED" in result["reply"]
    assert "ANPR entry log" in result["reply"]

    lines = read_reservation_lines(out_file)
    assert len(lines) == 1
    assert lines[0].startswith(
        f"Assyl Rakhmashev | 777ABC02 | {future_start} to {future_end} | "
    )


def test_graph_full_pipeline_rejected_skips_mcp_and_hides_watchlist(
    tmp_path: Path, monkeypatch
) -> None:
    db_path = tmp_path / "pipeline_rej.db"
    out_file = tmp_path / "approved_rej.txt"
    database.init_db(db_path)

    orig_save = reservations.save_reservation
    monkeypatch.setattr(
        reservations, "save_reservation", lambda req: orig_save(req, db_path=db_path)
    )

    mcp_app = create_mcp_app(output_file=out_file, api_token="mcp-tok")
    mcp_client = MCPReservationClient(api_token="mcp-tok", http_client=TestClient(mcp_app))

    admin_app = create_admin_app(db_path=db_path, api_token="adm-tok")
    admin_test_client = TestClient(admin_app)
    admin_api_client = admin_agent.AdminAPIClient(
        api_token="adm-tok", http_client=admin_test_client
    )

    future_start = (datetime.now(tz=UTC) + timedelta(days=3)).strftime("%Y-%m-%d 10:00")
    future_end = (datetime.now(tz=UTC) + timedelta(days=3)).strftime("%Y-%m-%d 12:00")

    customer_llm = ScriptedLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "submit_reservation",
                        "args": {
                            "first_name": "Eve",
                            "surname": "Driver",
                            "car_number": "BAD 000",
                            "start_time": future_start,
                            "end_time": future_end,
                        },
                        "id": "call_book_rej",
                    }
                ],
            ),
            AIMessage(content="Submitted for review."),
        ]
    )
    admin_llm = ScriptedLLM([AIMessage(content="Plate on watch list. Recommend DECLINE.")])

    compiled = graph.build_parking_graph(
        customer_llm=customer_llm,
        admin_llm=admin_llm,
        admin_api_client=admin_api_client,
        mcp_client=mcp_client,
        db_path=db_path,
        admin_wait_timeout=2.0,
        admin_poll_interval=0.05,
    )

    def human_rejects() -> None:
        admin_test_client.post(
            "/requests/1/decision",
            json={"decision": "rejected", "reason": "Watch list violation"},
            headers={"Authorization": "Bearer adm-tok"},
        )

    timer = threading.Timer(0.15, human_rejects)
    timer.start()
    try:
        result = graph.run_graph_turn(compiled, "Book BAD 000.", thread_id="s-rej")
    finally:
        timer.cancel()

    assert result["admin_status"] == "rejected"
    assert result["mcp_recorded"] is False
    assert "DECLINED" in result["reply"]
    assert "watch list" not in result["reply"].lower()
    assert not out_file.exists()
