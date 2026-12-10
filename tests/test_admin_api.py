from datetime import UTC, datetime
from pathlib import Path

from fastapi.testclient import TestClient

from parking_chatbot.admin_api import create_admin_app
from parking_chatbot.reservations import ReservationRequest, save_reservation

TEST_TOKEN = "secret-test-token"
AUTH_HEADERS = {"Authorization": f"Bearer {TEST_TOKEN}"}


def _seed_booking(db_path: Path, plate: str = "AB12 CDE") -> int:
    req = ReservationRequest(
        first_name="Alice",
        surname="Smith",
        car_number=plate,
        start_time=datetime(2026, 12, 15, 9, 0, tzinfo=UTC),
        end_time=datetime(2026, 12, 15, 13, 0, tzinfo=UTC),
        space_type="ev",
    )
    return save_reservation(req, db_path=db_path)["id"]


def test_admin_api_health_and_auth_enforcement(tmp_path: Path) -> None:
    app = create_admin_app(db_path=tmp_path / "admin.db", api_token=TEST_TOKEN)
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/requests").status_code == 401
    assert (
        client.get("/requests", headers={"Authorization": "Bearer wrong"}).status_code
        == 401
    )


def test_admin_api_submit_list_and_approve_flow(tmp_path: Path) -> None:
    db_path = tmp_path / "admin.db"
    res_id = _seed_booking(db_path)
    app = create_admin_app(db_path=db_path, api_token=TEST_TOKEN)
    client = TestClient(app)

    # Admin Agent attaches review brief
    post_resp = client.post(
        "/requests",
        json={"reservation_id": res_id, "admin_brief": "All checks passed. Recommend APPROVE."},
        headers=AUTH_HEADERS,
    )
    assert post_resp.status_code == 200
    assert post_resp.json()["reference"] == "RES-0001"
    assert "Recommend APPROVE" in post_resp.json()["admin_brief"]

    # Human admin lists pending requests
    pending = client.get("/requests?status=pending", headers=AUTH_HEADERS).json()
    assert len(pending) == 1
    assert pending[0]["id"] == res_id

    # Human admin approves
    dec_resp = client.post(
        f"/requests/{res_id}/decision",
        json={"decision": "approved", "reason": "See you soon!"},
        headers=AUTH_HEADERS,
    )
    assert dec_resp.status_code == 200
    body = dec_resp.json()
    assert body["status"] == "approved"
    assert body["admin_note"] == "See you soon!"
    assert body["decided_at"] is not None

    # Double-deciding returns 409 Conflict
    conflict = client.post(
        f"/requests/{res_id}/decision",
        json={"decision": "rejected", "reason": "Changed mind"},
        headers=AUTH_HEADERS,
    )
    assert conflict.status_code == 409


def test_admin_api_returns_404_for_missing_reservation(tmp_path: Path) -> None:
    app = create_admin_app(db_path=tmp_path / "admin.db", api_token=TEST_TOKEN)
    client = TestClient(app)

    assert client.get("/requests/999", headers=AUTH_HEADERS).status_code == 404
    assert (
        client.post(
            "/requests/999/decision",
            json={"decision": "approved"},
            headers=AUTH_HEADERS,
        ).status_code
        == 404
    )
