import re
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import tool
from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from parking_chatbot.config import SQLITE_DB_PATH

SpaceType = Literal["standard", "accessible", "ev", "motorcycle", "family"]

MIN_RESERVATION_HOURS = 1
MAX_RESERVATION_DAYS = 14
MAX_ADVANCE_DAYS = 60

PLATE_PATTERN = re.compile(r"^[A-Z0-9][A-Z0-9 -]{1,14}$")

RESERVATIONS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS reservations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    first_name TEXT NOT NULL,
    surname TEXT NOT NULL,
    car_number TEXT NOT NULL,
    start_time TEXT NOT NULL,
    end_time TEXT NOT NULL,
    space_type TEXT NOT NULL DEFAULT 'standard',
    status TEXT NOT NULL DEFAULT 'pending',
    admin_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    decided_at TEXT
);
"""


class ReservationRequest(BaseModel):
    """Validated customer booking details ready for admin approval."""

    first_name: str = Field(..., min_length=1, max_length=60)
    surname: str = Field(..., min_length=1, max_length=60)
    car_number: str = Field(..., min_length=2, max_length=15)
    start_time: datetime
    end_time: datetime
    space_type: SpaceType = "standard"

    @field_validator("first_name", "surname")
    @classmethod
    def strip_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("must not be empty")
        return cleaned

    @field_validator("car_number")
    @classmethod
    def normalize_plate(cls, value: str) -> str:
        cleaned = re.sub(r"\s+", " ", value.strip().upper())
        if not PLATE_PATTERN.match(cleaned):
            raise ValueError(
                "must be 2-15 characters using letters, digits, spaces, or hyphens"
            )
        return cleaned

    @field_validator("space_type", mode="before")
    @classmethod
    def normalize_space_type(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("start_time", "end_time", mode="after")
    @classmethod
    def ensure_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            return value.replace(tzinfo=UTC)
        return value.astimezone(UTC)

    @model_validator(mode="after")
    def validate_duration(self) -> "ReservationRequest":
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be after start_time")

        duration = self.end_time - self.start_time
        if duration < timedelta(hours=MIN_RESERVATION_HOURS):
            raise ValueError(
                f"minimum reservation duration is {MIN_RESERVATION_HOURS} hour"
            )
        if duration > timedelta(days=MAX_RESERVATION_DAYS):
            raise ValueError(
                f"maximum reservation duration is {MAX_RESERVATION_DAYS} days"
            )
        return self

    @property
    def full_name(self) -> str:
        return f"{self.first_name} {self.surname}"

    @property
    def reservation_period(self) -> str:
        return f"{self.start_time:%Y-%m-%d %H:%M} to {self.end_time:%Y-%m-%d %H:%M}"


def validate_booking_window(
    request: ReservationRequest, now: datetime | None = None
) -> None:
    """Enforce time-relative booking rules (not in the past, <= 60 days ahead)."""
    current = now or datetime.now(tz=UTC)
    if current.tzinfo is None:
        current = current.replace(tzinfo=UTC)

    if request.start_time < current - timedelta(minutes=5):
        raise ValueError("start_time cannot be in the past")
    if request.start_time > current + timedelta(days=MAX_ADVANCE_DAYS):
        raise ValueError(
            f"reservations can only be made up to {MAX_ADVANCE_DAYS} days in advance"
        )


def _connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.executescript(RESERVATIONS_SCHEMA_SQL)
    return conn


def save_reservation(
    request: ReservationRequest,
    db_path: Path = SQLITE_DB_PATH,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Persist a validated reservation with status='pending' and return the stored row."""
    created_at = (now or datetime.now(tz=UTC)).strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO reservations (
                first_name, surname, car_number, start_time, end_time,
                space_type, status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
            """,
            (
                request.first_name,
                request.surname,
                request.car_number,
                request.start_time.strftime("%Y-%m-%d %H:%M"),
                request.end_time.strftime("%Y-%m-%d %H:%M"),
                request.space_type,
                created_at,
            ),
        )
        row = conn.execute(
            "SELECT * FROM reservations WHERE id = ?", (cursor.lastrowid,)
        ).fetchone()
    return dict(row)


def get_reservation(
    reservation_id: int, db_path: Path = SQLITE_DB_PATH
) -> dict[str, Any] | None:
    """Fetch a single reservation by numeric ID, or None if not found."""
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT * FROM reservations WHERE id = ?", (reservation_id,)
        ).fetchone()
    return dict(row) if row else None


def format_reservation_ref(reservation_id: int) -> str:
    return f"RES-{reservation_id:04d}"


def _format_validation_error(err: ValidationError) -> str:
    parts = []
    for item in err.errors():
        loc = ".".join(str(x) for x in item["loc"])
        msg = item["msg"]
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "Invalid reservation details — " + "; ".join(parts)


@tool
def submit_reservation(
    first_name: str,
    surname: str,
    car_number: str,
    start_time: str,
    end_time: str,
    space_type: str = "standard",
) -> str:
    """Validate and submit a parking reservation request for administrator approval.

    Call this ONLY after collecting all required details from the customer:
    - first_name: customer's first name
    - surname: customer's surname / family name
    - car_number: vehicle licence plate (e.g., 'AB12 CDE' or '777ABC02')
    - start_time: start date and time in ISO format 'YYYY-MM-DD HH:MM'
    - end_time: end date and time in ISO format 'YYYY-MM-DD HH:MM'
    - space_type: optional ('standard', 'accessible', 'ev', 'motorcycle', 'family';
      defaults to 'standard')
    """
    try:
        req = ReservationRequest(
            first_name=first_name,
            surname=surname,
            car_number=car_number,
            start_time=start_time,  # type: ignore[arg-type]
            end_time=end_time,  # type: ignore[arg-type]
            space_type=space_type,  # type: ignore[arg-type]
        )
        validate_booking_window(req)
    except ValidationError as exc:
        return _format_validation_error(exc)
    except ValueError as exc:
        return f"Invalid reservation details — {exc}"

    saved = save_reservation(req)
    ref = format_reservation_ref(saved["id"])
    return (
        f"Reservation request submitted (Reference: {ref}, Status: pending admin approval).\n"
        f"- Name: {req.full_name}\n"
        f"- Car Number: {req.car_number}\n"
        f"- Space Type: {req.space_type}\n"
        f"- Period: {req.reservation_period}\n"
        "A team member will review your request shortly. "
        "Your booking is not guaranteed until confirmed."
    )
