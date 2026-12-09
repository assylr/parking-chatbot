from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from parking_chatbot import reservations


def test_reservation_request_normalizes_and_validates() -> None:
    req = reservations.ReservationRequest(
        first_name="  Alice ",
        surname=" Smith ",
        car_number=" ab12  cde ",
        start_time=datetime(2026, 12, 11, 9, 0, tzinfo=UTC),
        end_time=datetime(2026, 12, 11, 13, 30, tzinfo=UTC),
        space_type=" EV ",  # type: ignore[arg-type]
    )

    assert req.full_name == "Alice Smith"
    assert req.car_number == "AB12 CDE"
    assert req.space_type == "ev"
    assert req.reservation_period == "2026-12-11 09:00 to 2026-12-11 13:30"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        (
            {
                "first_name": "   ",
                "surname": "Smith",
                "car_number": "AB12 CDE",
                "start_time": datetime(2026, 12, 11, 9, 0, tzinfo=UTC),
                "end_time": datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
            },
            "must not be empty",
        ),
        (
            {
                "first_name": "Alice",
                "surname": "Smith",
                "car_number": "!!!",
                "start_time": datetime(2026, 12, 11, 9, 0, tzinfo=UTC),
                "end_time": datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
            },
            "2-15 characters",
        ),
        (
            {
                "first_name": "Alice",
                "surname": "Smith",
                "car_number": "AB12 CDE",
                "start_time": datetime(2026, 12, 11, 12, 0, tzinfo=UTC),
                "end_time": datetime(2026, 12, 11, 11, 0, tzinfo=UTC),
            },
            "end_time must be after start_time",
        ),
        (
            {
                "first_name": "Alice",
                "surname": "Smith",
                "car_number": "AB12 CDE",
                "start_time": datetime(2026, 12, 11, 9, 0, tzinfo=UTC),
                "end_time": datetime(2026, 12, 11, 9, 30, tzinfo=UTC),
            },
            "minimum reservation duration",
        ),
        (
            {
                "first_name": "Alice",
                "surname": "Smith",
                "car_number": "AB12 CDE",
                "start_time": datetime(2026, 12, 11, 9, 0, tzinfo=UTC),
                "end_time": datetime(2026, 12, 26, 9, 0, tzinfo=UTC),
            },
            "maximum reservation duration",
        ),
    ],
)
def test_reservation_request_rejects_invalid_inputs(kwargs: dict, match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        reservations.ReservationRequest(**kwargs)


def test_validate_booking_window_enforces_past_and_60_day_limit() -> None:
    now = datetime(2026, 12, 10, 12, 0, tzinfo=UTC)

    past_req = reservations.ReservationRequest(
        first_name="Alice",
        surname="Smith",
        car_number="AB12 CDE",
        start_time=now - timedelta(hours=2),
        end_time=now + timedelta(hours=1),
    )
    with pytest.raises(ValueError, match="past"):
        reservations.validate_booking_window(past_req, now=now)

    too_far_req = reservations.ReservationRequest(
        first_name="Alice",
        surname="Smith",
        car_number="AB12 CDE",
        start_time=now + timedelta(days=61),
        end_time=now + timedelta(days=61, hours=3),
    )
    with pytest.raises(ValueError, match="60 days"):
        reservations.validate_booking_window(too_far_req, now=now)


def test_save_and_get_reservation_in_sqlite(tmp_path: Path) -> None:
    db_path = tmp_path / "reservations.db"
    req = reservations.ReservationRequest(
        first_name="Bob",
        surname="Jones",
        car_number="777ABC02",
        start_time=datetime(2026, 12, 12, 10, 0, tzinfo=UTC),
        end_time=datetime(2026, 12, 12, 15, 0, tzinfo=UTC),
        space_type="ev",
    )

    saved = reservations.save_reservation(req, db_path=db_path)
    fetched = reservations.get_reservation(saved["id"], db_path=db_path)

    assert fetched is not None
    assert fetched["first_name"] == "Bob"
    assert fetched["car_number"] == "777ABC02"
    assert fetched["status"] == "pending"
    assert reservations.format_reservation_ref(saved["id"]) == "RES-0001"


def test_submit_reservation_tool_success_and_error(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "reservations.db"
    orig_save = reservations.save_reservation
    monkeypatch.setattr(
        reservations, "save_reservation", lambda req: orig_save(req, db_path=db_path)
    )

    future_start = (datetime.now(tz=UTC) + timedelta(days=2)).strftime("%Y-%m-%d 10:00")
    future_end = (datetime.now(tz=UTC) + timedelta(days=2)).strftime("%Y-%m-%d 14:00")

    ok = reservations.submit_reservation.invoke(
        {
            "first_name": "Jane",
            "surname": "Doe",
            "car_number": "xy99 zzz",
            "start_time": future_start,
            "end_time": future_end,
            "space_type": "standard",
        }
    )
    assert "RES-0001" in ok
    assert "XY99 ZZZ" in ok
    assert "pending admin approval" in ok

    bad = reservations.submit_reservation.invoke(
        {
            "first_name": "Jane",
            "surname": "Doe",
            "car_number": "XY99 ZZZ",
            "start_time": future_end,
            "end_time": future_start,
        }
    )
    assert "Invalid reservation details" in bad
    assert "end_time must be after start_time" in bad
