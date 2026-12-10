import sqlite3
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from parking_chatbot.config import SQLITE_DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS pricing (
    space_type TEXT PRIMARY KEY,
    hourly_rate REAL NOT NULL,
    daily_max REAL NOT NULL,
    currency TEXT NOT NULL DEFAULT 'USD'
);

CREATE TABLE IF NOT EXISTS operating_hours (
    day_of_week TEXT PRIMARY KEY,
    open_time TEXT NOT NULL,
    close_time TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS availability (
    space_type TEXT PRIMARY KEY,
    total_spaces INTEGER NOT NULL,
    available_spaces INTEGER NOT NULL,
    level TEXT NOT NULL
);
"""

# Seed data matches the 420 total spaces & space types described in data/docs/public/about.md
SEED_PRICING = [
    ("standard", 3.50, 22.00, "USD"),
    ("accessible", 3.50, 22.00, "USD"),
    ("ev", 4.50, 28.00, "USD"),
    ("motorcycle", 1.50, 10.00, "USD"),
    ("family", 3.50, 22.00, "USD"),
]

SEED_HOURS = [
    ("monday", "06:00", "23:00", "24/7 exit for parked vehicles"),
    ("tuesday", "06:00", "23:00", "24/7 exit for parked vehicles"),
    ("wednesday", "06:00", "23:00", "24/7 exit for parked vehicles"),
    ("thursday", "06:00", "23:00", "24/7 exit for parked vehicles"),
    ("friday", "06:00", "23:00", "24/7 exit for parked vehicles"),
    ("saturday", "07:00", "23:00", "24/7 exit for parked vehicles"),
    ("sunday", "08:00", "22:00", "24/7 exit for parked vehicles"),
]

SEED_AVAILABILITY = [
    ("standard", 328, 84, "L1-L5"),
    ("accessible", 18, 6, "L1"),
    ("ev", 24, 5, "L2"),
    ("motorcycle", 30, 12, "L1"),
    ("family", 20, 4, "L1-L2"),
]


def _connect(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    # Row lets us access columns by name (row["hourly_rate"]) and convert via dict(row)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path = SQLITE_DB_PATH, reset: bool = False) -> None:
    """Create tables and seed default dynamic parking data."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        if reset:
            conn.executescript(
                "DROP TABLE IF EXISTS pricing;"
                "DROP TABLE IF EXISTS operating_hours;"
                "DROP TABLE IF EXISTS availability;"
            )
        conn.executescript(SCHEMA_SQL)

        if conn.execute("SELECT COUNT(*) FROM pricing").fetchone()[0] == 0:
            conn.executemany(
                "INSERT OR IGNORE INTO pricing (space_type, hourly_rate, daily_max, currency) "
                "VALUES (?, ?, ?, ?)",
                SEED_PRICING,
            )
        if conn.execute("SELECT COUNT(*) FROM operating_hours").fetchone()[0] == 0:
            conn.executemany(
                "INSERT OR IGNORE INTO operating_hours (day_of_week, open_time, close_time, notes) "
                "VALUES (?, ?, ?, ?)",
                SEED_HOURS,
            )
        if conn.execute("SELECT COUNT(*) FROM availability").fetchone()[0] == 0:
            conn.executemany(
                "INSERT OR IGNORE INTO availability "
                "(space_type, total_spaces, available_spaces, level) "
                "VALUES (?, ?, ?, ?)",
                SEED_AVAILABILITY,
            )


def _ensure_db(db_path: Path) -> None:
    if not db_path.exists():
        init_db(db_path)
        return
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='pricing'"
        ).fetchone()
    if row is None:
        init_db(db_path)


VALID_SPACE_TYPES = ("standard", "accessible", "ev", "motorcycle", "family")


def query_pricing(
    space_type: str | None = None, db_path: Path = SQLITE_DB_PATH
) -> list[dict[str, Any]]:
    """Return pricing rows, optionally filtered by space_type (case-insensitive)."""
    _ensure_db(db_path)
    with _connect(db_path) as conn:
        if space_type:
            rows = conn.execute(
                "SELECT space_type, hourly_rate, daily_max, currency "
                "FROM pricing WHERE space_type = ?",
                (space_type.strip().lower(),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT space_type, hourly_rate, daily_max, currency "
                "FROM pricing ORDER BY space_type"
            ).fetchall()
    return [dict(row) for row in rows]


def query_operating_hours(
    day: str | None = None, db_path: Path = SQLITE_DB_PATH
) -> list[dict[str, Any]]:
    """Return operating hours rows, optionally filtered by day of week (e.g. 'monday')."""
    _ensure_db(db_path)
    with _connect(db_path) as conn:
        if day:
            rows = conn.execute(
                "SELECT day_of_week, open_time, close_time, notes "
                "FROM operating_hours WHERE day_of_week = ?",
                (day.strip().lower(),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT day_of_week, open_time, close_time, notes "
                "FROM operating_hours ORDER BY rowid"
            ).fetchall()
    return [dict(row) for row in rows]


def query_availability(
    space_type: str | None = None, db_path: Path = SQLITE_DB_PATH
) -> list[dict[str, Any]]:
    """Return space availability rows, optionally filtered by space_type."""
    _ensure_db(db_path)
    with _connect(db_path) as conn:
        if space_type:
            rows = conn.execute(
                "SELECT space_type, total_spaces, available_spaces, level "
                "FROM availability WHERE space_type = ?",
                (space_type.strip().lower(),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT space_type, total_spaces, available_spaces, level "
                "FROM availability ORDER BY space_type"
            ).fetchall()
    return [dict(row) for row in rows]


def update_pricing(
    space_type: str,
    hourly_rate: float,
    daily_max: float,
    db_path: Path = SQLITE_DB_PATH,
) -> dict[str, Any] | None:
    """Update hourly_rate and daily_max for a space type and return the updated row."""
    _ensure_db(db_path)
    key = space_type.strip().lower()
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE pricing SET hourly_rate = ?, daily_max = ? WHERE space_type = ?",
            (hourly_rate, daily_max, key),
        )
        row = conn.execute(
            "SELECT space_type, hourly_rate, daily_max, currency "
            "FROM pricing WHERE space_type = ?",
            (key,),
        ).fetchone()
    return dict(row) if row else None


def update_operating_hours(
    day: str,
    open_time: str,
    close_time: str,
    notes: str = "",
    db_path: Path = SQLITE_DB_PATH,
) -> dict[str, Any] | None:
    """Update opening/closing times and notes for a day of the week."""
    _ensure_db(db_path)
    key = day.strip().lower()
    with _connect(db_path) as conn:
        conn.execute(
            "UPDATE operating_hours SET open_time = ?, close_time = ?, notes = ? "
            "WHERE day_of_week = ?",
            (open_time.strip(), close_time.strip(), notes.strip(), key),
        )
        row = conn.execute(
            "SELECT day_of_week, open_time, close_time, notes "
            "FROM operating_hours WHERE day_of_week = ?",
            (key,),
        ).fetchone()
    return dict(row) if row else None


def update_availability(
    space_type: str,
    available_spaces: int,
    db_path: Path = SQLITE_DB_PATH,
) -> dict[str, Any] | None:
    """Update available_spaces for a space type, validating 0 <= available <= total."""
    _ensure_db(db_path)
    key = space_type.strip().lower()
    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT total_spaces FROM availability WHERE space_type = ?", (key,)
        ).fetchone()
        if existing is None:
            return None
        total = existing["total_spaces"]
        if available_spaces < 0 or available_spaces > total:
            raise ValueError(
                f"available_spaces must be between 0 and {total} for '{key}'"
            )
        conn.execute(
            "UPDATE availability SET available_spaces = ? WHERE space_type = ?",
            (available_spaces, key),
        )
        row = conn.execute(
            "SELECT space_type, total_spaces, available_spaces, level "
            "FROM availability WHERE space_type = ?",
            (key,),
        ).fetchone()
    return dict(row) if row else None


@tool
def get_pricing(space_type: str | None = None) -> str:
    """Get current parking prices (hourly rate and daily cap) from the database.

    Optional `space_type` filter: 'standard', 'accessible', 'ev', 'motorcycle', or 'family'.
    Leave `space_type` empty to list prices for all space types.
    """
    rows = query_pricing(space_type)
    if not rows:
        valid = ", ".join(VALID_SPACE_TYPES)
        return f"No pricing found for {space_type!r}. Valid space types: {valid}."

    return "\n".join(
        f"{r['space_type']}: {r['hourly_rate']:.2f} {r['currency']}/hour "
        f"(daily max: {r['daily_max']:.2f} {r['currency']})"
        for r in rows
    )


@tool
def get_operating_hours(day: str | None = None) -> str:
    """Get SkyPark Central opening and closing hours from the database.

    Optional `day` filter: day of week such as 'monday', 'saturday', 'sunday'.
    Leave `day` empty to return hours for the entire week.
    """
    rows = query_operating_hours(day)
    if not rows:
        return (
            f"No operating hours found for {day!r}. "
            "Use a day of the week (monday through sunday)."
        )

    lines = []
    for r in rows:
        note = f" ({r['notes']})" if r["notes"] else ""
        lines.append(f"{r['day_of_week'].capitalize()}: {r['open_time']}-{r['close_time']}{note}")
    return "\n".join(lines)


@tool
def check_availability(space_type: str | None = None) -> str:
    """Check live parking space availability from the database.

    Optional `space_type` filter: 'standard', 'accessible', 'ev', 'motorcycle', or 'family'.
    Leave `space_type` empty to check availability across all space types.
    """
    rows = query_availability(space_type)
    if not rows:
        valid = ", ".join(VALID_SPACE_TYPES)
        return f"No availability data for {space_type!r}. Valid space types: {valid}."

    return "\n".join(
        f"{r['space_type']} ({r['level']}): {r['available_spaces']} of "
        f"{r['total_spaces']} spaces available"
        for r in rows
    )


def main() -> None:
    """Reset and seed the SQLite database (`uv run parking-seed`)."""
    from parking_chatbot.reservations import reset_watch_list

    init_db(reset=True)
    reset_watch_list()
    print(f"Seeded SQLite database at {SQLITE_DB_PATH}")


if __name__ == "__main__":
    main()
