import threading
from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage

from parking_chatbot import admin_agent, database
from parking_chatbot.admin_api import create_admin_app
from parking_chatbot.reservations import ReservationRequest, save_reservation


class FakeAdminLLM:
    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)

    def invoke(self, _messages: list[BaseMessage]) -> AIMessage:
        return self._responses.pop(0)


def test_evaluate_reservation_checks_detects_watchlist_and_overlap(tmp_path: Path) -> None:
    db_path = tmp_path / "checks.db"
    database.init_db(db_path)

    # Clean reservation passes all checks
    clean_req = ReservationRequest(
        first_name="Alice",
        surname="Smith",
        car_number="OK 123",
        start_time=datetime(2026, 12, 15, 9, 0, tzinfo=UTC),
        end_time=datetime(2026, 12, 15, 13, 0, tzinfo=UTC),
        space_type="standard",
    )
    clean_id = save_reservation(clean_req, db_path=db_path)["id"]
    clean_report = admin_agent.evaluate_reservation_checks(clean_id, db_path=db_path)
    assert clean_report["all_passed"] is True

    # Overlapping booking for the same plate fails overlap check
    overlap_req = ReservationRequest(
        first_name="Alice",
        surname="Smith",
        car_number="OK 123",
        start_time=datetime(2026, 12, 15, 11, 0, tzinfo=UTC),
        end_time=datetime(2026, 12, 15, 15, 0, tzinfo=UTC),
        space_type="standard",
    )
    overlap_id = save_reservation(overlap_req, db_path=db_path)["id"]
    overlap_report = admin_agent.evaluate_reservation_checks(overlap_id, db_path=db_path)
    assert overlap_report["no_overlap_ok"] is False
    assert overlap_report["all_passed"] is False

    # Watch-list plate ('BAD 000') fails watch-list check
    watch_req = ReservationRequest(
        first_name="Eve",
        surname="Driver",
        car_number="BAD 000",
        start_time=datetime(2026, 12, 16, 10, 0, tzinfo=UTC),
        end_time=datetime(2026, 12, 16, 12, 0, tzinfo=UTC),
        space_type="standard",
    )
    watch_id = save_reservation(watch_req, db_path=db_path)["id"]
    watch_report = admin_agent.evaluate_reservation_checks(watch_id, db_path=db_path)
    assert watch_report["watch_list_ok"] is False
    assert watch_report["all_passed"] is False


def test_format_customer_decision_hides_watchlist_details() -> None:
    row = {
        "id": 3,
        "first_name": "Eve",
        "surname": "Driver",
        "car_number": "BAD 000",
        "space_type": "standard",
        "start_time": "2026-12-16 10:00",
        "end_time": "2026-12-16 12:00",
        "status": "rejected",
        "admin_note": "Declined: plate is on watch list for 3 no-shows",
        "decided_at": "2026-12-10 10:00:00",
    }
    msg = admin_agent.format_customer_decision(row)
    assert "DECLINED" in msg
    assert "watch list" not in msg.lower()
    assert "no-shows" not in msg.lower()
    assert "Please contact our office" in msg


def test_escalate_reservation_end_to_end_with_admin_api(tmp_path: Path) -> None:
    db_path = tmp_path / "e2e.db"
    database.init_db(db_path)
    token = "test-hitl-token"
    app = create_admin_app(db_path=db_path, api_token=token)
    test_client = TestClient(app)

    req = ReservationRequest(
        first_name="Assyl",
        surname="Rakhmashev",
        car_number="777ABC02",
        start_time=datetime(2026, 12, 18, 10, 0, tzinfo=UTC),
        end_time=datetime(2026, 12, 18, 14, 0, tzinfo=UTC),
        space_type="ev",
    )
    res_id = save_reservation(req, db_path=db_path)["id"]

    # Simulate human admin approving shortly after escalation starts
    def human_admin_approves() -> None:
        test_client.post(
            f"/requests/{res_id}/decision",
            json={"decision": "approved", "reason": "EV bay reserved on L2."},
            headers={"Authorization": f"Bearer {token}"},
        )

    fake_llm = FakeAdminLLM(
        [AIMessage(content="Summary: RES-0001 passes all checks. Recommendation: APPROVE.")]
    )
    api_client = admin_agent.AdminAPIClient(api_token=token, http_client=test_client)

    timer = threading.Timer(0.1, human_admin_approves)
    timer.start()
    try:
        result = admin_agent.escalate_reservation(
            reservation_id=res_id,
            llm=fake_llm,
            api_client=api_client,
            db_path=db_path,
            wait_timeout=2.0,
            poll_interval=0.05,
        )
    finally:
        timer.cancel()

    assert result.status == "approved"
    assert result.reference == "RES-0001"
    assert "APPROVED" in result.customer_message
    assert "EV bay reserved on L2." in result.customer_message
