from pathlib import Path

from parking_chatbot import database


def test_init_db_seeds_consistent_totals(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    database.init_db(db_path)

    avail = database.query_availability(db_path=db_path)
    assert sum(row["total_spaces"] for row in avail) == 420
    assert len(database.query_pricing(db_path=db_path)) == 5
    assert len(database.query_operating_hours(db_path=db_path)) == 7


def test_query_pricing_filters_case_insensitively(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    rows = database.query_pricing("  EV ", db_path=db_path)

    assert len(rows) == 1
    assert rows[0]["space_type"] == "ev"
    assert rows[0]["hourly_rate"] == 4.50
    assert database.query_pricing("helicopter", db_path=db_path) == []


def test_query_operating_hours_preserves_week_order(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    all_days = database.query_operating_hours(db_path=db_path)
    assert [r["day_of_week"] for r in all_days] == [
        "monday",
        "tuesday",
        "wednesday",
        "thursday",
        "friday",
        "saturday",
        "sunday",
    ]
    sunday = database.query_operating_hours("Sunday", db_path=db_path)
    assert sunday[0]["open_time"] == "08:00"
    assert sunday[0]["close_time"] == "22:00"


def test_sql_tools_format_results_and_handle_invalid_filters(tmp_path: Path, monkeypatch) -> None:
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(database, "SQLITE_DB_PATH", db_path)

    # Also patch default argument path via query wrapper so @tool uses tmp_path
    orig_pricing = database.query_pricing
    orig_hours = database.query_operating_hours
    orig_avail = database.query_availability
    monkeypatch.setattr(database, "query_pricing", lambda s=None: orig_pricing(s, db_path))
    monkeypatch.setattr(database, "query_operating_hours", lambda d=None: orig_hours(d, db_path))
    monkeypatch.setattr(database, "query_availability", lambda s=None: orig_avail(s, db_path))

    assert "4.50 USD/hour" in database.get_pricing.invoke({"space_type": "ev"})
    assert "Valid space types" in database.get_pricing.invoke({"space_type": "boat"})

    assert "Sunday: 08:00-22:00" in database.get_operating_hours.invoke({"day": "sunday"})
    assert "No operating hours found" in database.get_operating_hours.invoke({"day": "funday"})

    assert "5 of 24 spaces available" in database.check_availability.invoke({"space_type": "ev"})
    assert "Valid space types" in database.check_availability.invoke({"space_type": "truck"})


def test_ensure_db_recovers_when_reservations_created_db_first(tmp_path: Path) -> None:
    """Regression: opening reservations before parking-seed must not break pricing queries."""
    from parking_chatbot import reservations

    db_path = tmp_path / "fresh.db"
    # Creates db_path containing only `reservations` and `watch_list`
    assert reservations.list_reservations(db_path=db_path) == []

    # Now database queries must still create & seed `pricing`, `operating_hours`, `availability`
    pricing = database.query_pricing("ev", db_path=db_path)
    assert len(pricing) == 1
    assert pricing[0]["hourly_rate"] == 4.50
