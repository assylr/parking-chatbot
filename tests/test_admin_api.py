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

    # Regression: empty configured token must never grant access
    empty_tok_app = create_admin_app(db_path=tmp_path / "empty.db", api_token="")
    empty_client = TestClient(empty_tok_app)
    assert (
        empty_client.get("/requests", headers={"Authorization": "Bearer "}).status_code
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


def test_admin_dashboard_and_management_endpoints(tmp_path: Path) -> None:
    db_path = tmp_path / "mgmt.db"
    log_file = tmp_path / "approved.txt"
    log_file.write_text(
        "Alice Smith | AB12 CDE | 2026-12-20 09:00 to 2026-12-20 12:00 | 2026-12-10 12:00:00\n",
        encoding="utf-8",
    )
    app = create_admin_app(
        db_path=db_path, api_token=TEST_TOKEN, approved_log_file=log_file
    )
    client = TestClient(app)

    # Dashboard HTML served at root
    dash = client.get("/")
    assert dash.status_code == 200
    assert "SkyPark Central" in dash.text

    # Update pricing
    p_resp = client.put(
        "/pricing/ev",
        json={"hourly_rate": 6.0, "daily_max": 35.0},
        headers=AUTH_HEADERS,
    )
    assert p_resp.status_code == 200
    assert p_resp.json()["hourly_rate"] == 6.0

    # Update operating hours
    h_resp = client.put(
        "/hours/sunday",
        json={"open_time": "09:00", "close_time": "21:00", "notes": "Winter hours"},
        headers=AUTH_HEADERS,
    )
    assert h_resp.status_code == 200
    assert h_resp.json()["open_time"] == "09:00"

    # Update availability + enforce bounds
    a_ok = client.put(
        "/availability/ev",
        json={"available_spaces": 2},
        headers=AUTH_HEADERS,
    )
    assert a_ok.status_code == 200
    assert a_ok.json()["available_spaces"] == 2
    a_bad = client.put(
        "/availability/ev",
        json={"available_spaces": 999},
        headers=AUTH_HEADERS,
    )
    assert a_bad.status_code == 400

    # Watch list add + list + delete
    wl_add = client.post(
        "/watch-list",
        json={"car_number": "xyz 999", "reason": "Unpaid invoice"},
        headers=AUTH_HEADERS,
    )
    assert wl_add.status_code == 201
    assert wl_add.json()["car_number"] == "XYZ 999"
    assert client.delete("/watch-list/XYZ 999", headers=AUTH_HEADERS).status_code == 200

    # ANPR approved log endpoint
    log_resp = client.get("/approved-log", headers=AUTH_HEADERS).json()
    assert log_resp["count"] == 1
    assert "Alice Smith | AB12 CDE" in log_resp["entries"][0]
