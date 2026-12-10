import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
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
FORBIDDEN_NAME_CHARS = re.compile(r"[\r\n|]")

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
    admin_brief TEXT NOT NULL DEFAULT '',
    admin_note TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    decided_at TEXT
);

CREATE TABLE IF NOT EXISTS watch_list (
    car_number TEXT PRIMARY KEY,
    reason TEXT NOT NULL
);
"""

SEED_WATCH_LIST = [
    ("BAD 000", "Three or more no-shows in the last 6 months"),
]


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
        if FORBIDDEN_NAME_CHARS.search(value):
            raise ValueError("must not contain newline or '|' characters")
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
    watch_table_existed = (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='watch_list'"
        ).fetchone()
        is not None
    )
    conn.executescript(RESERVATIONS_SCHEMA_SQL)
    # Migrate older Stage 1 databases that lack the `admin_brief` column
    cols = {row["name"] for row in conn.execute("PRAGMA table_info(reservations)").fetchall()}
    if "admin_brief" not in cols:
        conn.execute("ALTER TABLE reservations ADD COLUMN admin_brief TEXT NOT NULL DEFAULT ''")
    # Seed default watch-list entry ONLY on initial table creation (so admins can empty it)
    if not watch_table_existed:
        conn.executemany(
            "INSERT OR IGNORE INTO watch_list (car_number, reason) VALUES (?, ?)",
            SEED_WATCH_LIST,
        )
    return conn


def reset_watch_list(db_path: Path = SQLITE_DB_PATH) -> None:
    """Reset the watch_list table back to default seed rows (used by `parking-seed`)."""
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM watch_list")
        conn.executemany(
            "INSERT OR IGNORE INTO watch_list (car_number, reason) VALUES (?, ?)",
            SEED_WATCH_LIST,
        )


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


def list_reservations(
    status: str | None = None, db_path: Path = SQLITE_DB_PATH
) -> list[dict[str, Any]]:
    """Return reservations, optionally filtered by status ('pending'|'approved'|'rejected')."""
    with _connect(db_path) as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM reservations WHERE status = ? ORDER BY id DESC",
                (status.strip().lower(),),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM reservations ORDER BY id DESC").fetchall()
    return [dict(row) for row in rows]


def save_admin_brief(
    reservation_id: int, brief: str, db_path: Path = SQLITE_DB_PATH
) -> dict[str, Any] | None:
    """Attach the Admin Agent's review brief to a reservation and return the updated row."""
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE reservations SET admin_brief = ? WHERE id = ?",
            (brief, reservation_id),
        )
        row = conn.execute(
            "SELECT * FROM reservations WHERE id = ?", (reservation_id,)
        ).fetchone()
    return dict(row) if row else None


def update_reservation_decision(
    reservation_id: int,
    decision: Literal["approved", "rejected"],
    admin_note: str = "",
    db_path: Path = SQLITE_DB_PATH,
    now: datetime | None = None,
) -> dict[str, Any] | None:
    """Atomically record the human admin's approve/reject decision for a pending booking.

    Returns None if the reservation does not exist or was already decided.
    """
    decided_at = (now or datetime.now(tz=UTC)).strftime("%Y-%m-%d %H:%M:%S")
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            UPDATE reservations
            SET status = ?, admin_note = ?, decided_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (decision, admin_note.strip(), decided_at, reservation_id),
        )
        if cur.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM reservations WHERE id = ?", (reservation_id,)
        ).fetchone()
    return dict(row) if row else None


def find_overlapping_reservations(
    car_number: str,
    start_time: str,
    end_time: str,
    exclude_id: int | None = None,
    db_path: Path = SQLITE_DB_PATH,
) -> list[dict[str, Any]]:
    """Find non-rejected reservations for the same plate overlapping [start_time, end_time]."""
    normalized_plate = re.sub(r"\s+", " ", car_number.strip().upper())
    with _connect(db_path) as conn:
        if exclude_id is not None:
            rows = conn.execute(
                """
                SELECT * FROM reservations
                WHERE car_number = ?
                  AND id != ?
                  AND status != 'rejected'
                  AND start_time < ?
                  AND end_time > ?
                """,
                (normalized_plate, exclude_id, end_time, start_time),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM reservations
                WHERE car_number = ?
                  AND status != 'rejected'
                  AND start_time < ?
                  AND end_time > ?
                """,
                (normalized_plate, end_time, start_time),
            ).fetchall()
    return [dict(row) for row in rows]


def check_watch_list(
    car_number: str, db_path: Path = SQLITE_DB_PATH
) -> dict[str, Any] | None:
    """Return the watch-list entry for `car_number`, or None if clear."""
    normalized_plate = re.sub(r"\s+", " ", car_number.strip().upper())
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT car_number, reason FROM watch_list WHERE car_number = ?",
            (normalized_plate,),
        ).fetchone()
    return dict(row) if row else None


def list_watch_list(db_path: Path = SQLITE_DB_PATH) -> list[dict[str, Any]]:
    """Return all vehicles currently on the internal watch list."""
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT car_number, reason FROM watch_list ORDER BY car_number"
        ).fetchall()
    return [dict(row) for row in rows]


def add_watch_list_entry(
    car_number: str, reason: str, db_path: Path = SQLITE_DB_PATH
) -> dict[str, Any]:
    """Insert or update a watch-list entry for a vehicle licence plate."""
    normalized_plate = re.sub(r"\s+", " ", car_number.strip().upper())
    if not PLATE_PATTERN.match(normalized_plate):
        raise ValueError("Invalid licence plate format")
    cleaned_reason = reason.strip()
    if not cleaned_reason:
        raise ValueError("Watch-list reason must not be empty")
    with _connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO watch_list (car_number, reason) VALUES (?, ?)",
            (normalized_plate, cleaned_reason),
        )
    return {"car_number": normalized_plate, "reason": cleaned_reason}


def remove_watch_list_entry(car_number: str, db_path: Path = SQLITE_DB_PATH) -> bool:
    """Remove a plate from the watch list. Returns True if a row was deleted."""
    normalized_plate = re.sub(r"\s+", " ", car_number.strip().upper())
    with _connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM watch_list WHERE car_number = ?", (normalized_plate,)
        )
    return cur.rowcount > 0


def find_reservations_by_plate(
    car_number: str, db_path: Path = SQLITE_DB_PATH, limit: int = 3
) -> list[dict[str, Any]]:
    """Return the most recent reservations matching a normalized licence plate."""
    normalized_plate = re.sub(r"\s+", " ", car_number.strip().upper())
    with _connect(db_path) as conn:
        rows = conn.execute(
            "SELECT * FROM reservations WHERE car_number = ? ORDER BY id DESC LIMIT ?",
            (normalized_plate, limit),
        ).fetchall()
    return [dict(row) for row in rows]


def format_reservation_ref(reservation_id: int) -> str:
    return f"RES-{reservation_id:04d}"


def _format_validation_error(err: ValidationError) -> str:
    parts = []
    for item in err.errors():
        loc = ".".join(str(x) for x in item["loc"])
        msg = item["msg"]
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "Invalid reservation details — " + "; ".join(parts)


_DEFER_ESCALATION: ContextVar[bool] = ContextVar("defer_escalation", default=False)
_CAPTURED_RESERVATION_IDS: ContextVar[list[int] | None] = ContextVar(
    "captured_reservation_ids", default=None
)


@contextmanager
def capture_reservations_for_graph() -> Iterator[list[int]]:
    """Defer inline admin escalation while LangGraph orchestrates downstream nodes."""
    captured: list[int] = []
    t1 = _DEFER_ESCALATION.set(True)
    t2 = _CAPTURED_RESERVATION_IDS.set(captured)
    try:
        yield captured
    finally:
        _DEFER_ESCALATION.reset(t1)
        _CAPTURED_RESERVATION_IDS.reset(t2)


def _escalate_to_admin(reservation_id: int) -> str | None:
    """Hand off a saved reservation to the Stage 2 Admin Agent."""
    from parking_chatbot.admin_agent import escalate_reservation

    result = escalate_reservation(reservation_id)
    return result.customer_message


def parse_reservation_id(reference: str) -> int | None:
    """Parse 'RES-0001' or '1' into integer ID 1, or None if invalid."""
    match = re.fullmatch(r"(?:RES-)?0*(\d+)", reference.strip().upper())
    return int(match.group(1)) if match else None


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
    captured = _CAPTURED_RESERVATION_IDS.get()
    if captured is not None:
        captured.append(saved["id"])

    if not _DEFER_ESCALATION.get():
        escalated_message = _escalate_to_admin(saved["id"])
        if escalated_message:
            return escalated_message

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


@tool
def check_reservation_status(
    reservation_ref: str | None = None,
    car_number: str | None = None,
) -> str:
    """Check the approval status of a reservation by reference ID or licence plate.

    Provide either:
    - reservation_ref: e.g. 'RES-0001' or '1'
    - car_number: vehicle licence plate, e.g. 'AB12 CDE' or '777ABC02'
    For privacy, lookup by customer name alone is not supported.
    """
    from parking_chatbot.admin_agent import format_customer_decision

    if reservation_ref:
        reservation_id = parse_reservation_id(reservation_ref)
        if reservation_id is None:
            return (
                f"Invalid reservation reference {reservation_ref!r}. "
                "Please provide a reference like 'RES-0001' or your vehicle licence plate."
            )
        row = get_reservation(reservation_id)
        if row is None:
            return (
                f"No reservation found with reference "
                f"{format_reservation_ref(reservation_id)}."
            )
        return format_customer_decision(row)

    if car_number:
        matches = find_reservations_by_plate(car_number)
        if not matches:
            return f"No reservations found for licence plate {car_number.strip().upper()!r}."
        return "\n\n---\n\n".join(format_customer_decision(row) for row in matches)

    return (
        "Please provide either your reservation reference (e.g. 'RES-0001') "
        "or your vehicle licence plate so I can check your booking status."
    )
