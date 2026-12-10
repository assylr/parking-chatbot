import logging
import secrets
from pathlib import Path
from typing import Annotated, Any, Literal

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field, model_validator

from parking_chatbot.config import (
    ADMIN_API_HOST,
    ADMIN_API_PORT,
    APPROVED_RESERVATIONS_FILE,
    SQLITE_DB_PATH,
    get_admin_api_token,
)
from parking_chatbot.database import (
    query_availability,
    query_operating_hours,
    query_pricing,
    update_availability,
    update_operating_hours,
    update_pricing,
)
from parking_chatbot.mcp_client import MCPReservationClient, record_reservation_via_mcp
from parking_chatbot.mcp_server import read_reservation_lines
from parking_chatbot.reservations import (
    add_watch_list_entry,
    format_reservation_ref,
    get_reservation,
    list_reservations,
    list_watch_list,
    remove_watch_list_entry,
    save_admin_brief,
    update_reservation_decision,
)

DASHBOARD_HTML_PATH = Path(__file__).resolve().parent / "static" / "admin_dashboard.html"
TIME_HHMM_PATTERN = r"^(?:[01]\d|2[0-3]):[0-5]\d$"
logger = logging.getLogger(__name__)


class EscalationPayload(BaseModel):
    """Payload sent by the Admin Agent to queue a reservation for human review."""

    reservation_id: int = Field(..., ge=1)
    admin_brief: str = Field(..., min_length=1, max_length=4000)


class AdminDecisionPayload(BaseModel):
    """Payload submitted by the human administrator to approve or reject a booking."""

    decision: Literal["approved", "rejected"]
    reason: str = Field(
        default="",
        max_length=500,
        description="Optional polite message shown to the customer (required when declining).",
    )


class PricingUpdatePayload(BaseModel):
    hourly_rate: float = Field(..., gt=0, le=500)
    daily_max: float = Field(..., gt=0, le=2000)

    @model_validator(mode="after")
    def validate_cap(self) -> "PricingUpdatePayload":
        if self.daily_max < self.hourly_rate:
            raise ValueError("daily_max must be greater than or equal to hourly_rate")
        return self


class HoursUpdatePayload(BaseModel):
    open_time: str = Field(..., pattern=TIME_HHMM_PATTERN)
    close_time: str = Field(..., pattern=TIME_HHMM_PATTERN)
    notes: str = Field(default="", max_length=200)


class AvailabilityUpdatePayload(BaseModel):
    available_spaces: int = Field(..., ge=0)


class WatchListPayload(BaseModel):
    car_number: str = Field(..., min_length=2, max_length=15)
    reason: str = Field(..., min_length=1, max_length=300)


class ReservationResponse(BaseModel):
    id: int
    reference: str
    first_name: str
    surname: str
    car_number: str
    start_time: str
    end_time: str
    space_type: str
    status: str
    admin_brief: str
    admin_note: str
    created_at: str
    decided_at: str | None = None


def _to_response(row: dict[str, Any]) -> ReservationResponse:
    return ReservationResponse(
        reference=format_reservation_ref(row["id"]),
        **row,
    )


def create_admin_app(
    db_path: Path = SQLITE_DB_PATH,
    api_token: str | None = None,
    mcp_client: MCPReservationClient | None = None,
    auto_record_mcp: bool = False,
    approved_log_file: Path = APPROVED_RESERVATIONS_FILE,
) -> FastAPI:
    """Create the FastAPI app for human-in-the-loop reservation approval & management."""
    app = FastAPI(
        title="SkyPark Central — Admin Approval API",
        description=(
            "Human-in-the-loop administrator portal for reviewing and approving "
            "or declining parking reservation requests and managing live rates/hours."
        ),
        version="1.1.0",
    )
    bearer_scheme = HTTPBearer(auto_error=False)

    def require_admin_token(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    ) -> None:
        expected = api_token if api_token is not None else get_admin_api_token()
        if not expected or creds is None or not secrets.compare_digest(creds.credentials, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing admin Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def admin_dashboard() -> HTMLResponse:
        return HTMLResponse(DASHBOARD_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # --- Reservation approval endpoints ---

    @app.post(
        "/requests",
        response_model=ReservationResponse,
        dependencies=[Depends(require_admin_token)],
    )
    def submit_for_review(payload: EscalationPayload) -> ReservationResponse:
        existing = get_reservation(payload.reservation_id, db_path=db_path)
        if existing is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Reservation {payload.reservation_id} not found.",
            )
        updated = save_admin_brief(
            payload.reservation_id, payload.admin_brief, db_path=db_path
        )
        assert updated is not None
        return _to_response(updated)

    @app.get(
        "/requests",
        response_model=list[ReservationResponse],
        dependencies=[Depends(require_admin_token)],
    )
    def get_requests(
        status_filter: Annotated[
            Literal["pending", "approved", "rejected"] | None,
            Query(alias="status"),
        ] = None,
    ) -> list[ReservationResponse]:
        rows = list_reservations(status=status_filter, db_path=db_path)
        return [_to_response(row) for row in rows]

    @app.get(
        "/requests/{reservation_id}",
        response_model=ReservationResponse,
        dependencies=[Depends(require_admin_token)],
    )
    def get_request(reservation_id: int) -> ReservationResponse:
        row = get_reservation(reservation_id, db_path=db_path)
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Reservation {reservation_id} not found.",
            )
        return _to_response(row)

    @app.post(
        "/requests/{reservation_id}/decision",
        response_model=ReservationResponse,
        dependencies=[Depends(require_admin_token)],
    )
    def decide_request(
        reservation_id: int, payload: AdminDecisionPayload
    ) -> ReservationResponse:
        row = get_reservation(reservation_id, db_path=db_path)
        if row is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Reservation {reservation_id} not found.",
            )
        if row["status"] != "pending":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Reservation {format_reservation_ref(reservation_id)} "
                    f"is already {row['status']}."
                ),
            )
        updated = update_reservation_decision(
            reservation_id=reservation_id,
            decision=payload.decision,
            admin_note=payload.reason,
            db_path=db_path,
        )
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Reservation {format_reservation_ref(reservation_id)} "
                    "was already decided."
                ),
            )
        if payload.decision == "approved" and (mcp_client is not None or auto_record_mcp):
            ok, msg = record_reservation_via_mcp(updated, client=mcp_client)
            if not ok:
                logger.warning(
                    "MCP recording failed for %s: %s",
                    format_reservation_ref(reservation_id),
                    msg,
                )
        return _to_response(updated)

    # --- Live dynamic operations management endpoints ---

    @app.get("/pricing", dependencies=[Depends(require_admin_token)])
    def get_all_pricing() -> list[dict[str, Any]]:
        return query_pricing(db_path=db_path)

    @app.put("/pricing/{space_type}", dependencies=[Depends(require_admin_token)])
    def edit_pricing(
        space_type: str, payload: PricingUpdatePayload
    ) -> dict[str, Any]:
        updated = update_pricing(
            space_type,
            hourly_rate=payload.hourly_rate,
            daily_max=payload.daily_max,
            db_path=db_path,
        )
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown space type: {space_type!r}",
            )
        return updated

    @app.get("/hours", dependencies=[Depends(require_admin_token)])
    def get_all_hours() -> list[dict[str, Any]]:
        return query_operating_hours(db_path=db_path)

    @app.put("/hours/{day}", dependencies=[Depends(require_admin_token)])
    def edit_hours(day: str, payload: HoursUpdatePayload) -> dict[str, Any]:
        updated = update_operating_hours(
            day,
            open_time=payload.open_time,
            close_time=payload.close_time,
            notes=payload.notes,
            db_path=db_path,
        )
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown day of week: {day!r}",
            )
        return updated

    @app.get("/availability", dependencies=[Depends(require_admin_token)])
    def get_all_availability() -> list[dict[str, Any]]:
        return query_availability(db_path=db_path)

    @app.put("/availability/{space_type}", dependencies=[Depends(require_admin_token)])
    def edit_availability(
        space_type: str, payload: AvailabilityUpdatePayload
    ) -> dict[str, Any]:
        try:
            updated = update_availability(
                space_type,
                available_spaces=payload.available_spaces,
                db_path=db_path,
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc
        if updated is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Unknown space type: {space_type!r}",
            )
        return updated

    @app.get("/watch-list", dependencies=[Depends(require_admin_token)])
    def get_watch_list() -> list[dict[str, Any]]:
        return list_watch_list(db_path=db_path)

    @app.post(
        "/watch-list",
        status_code=status.HTTP_201_CREATED,
        dependencies=[Depends(require_admin_token)],
    )
    def create_watch_list_entry(payload: WatchListPayload) -> dict[str, Any]:
        try:
            return add_watch_list_entry(
                payload.car_number, payload.reason, db_path=db_path
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)
            ) from exc

    @app.delete("/watch-list/{car_number}", dependencies=[Depends(require_admin_token)])
    def delete_watch_list_entry(car_number: str) -> dict[str, str]:
        removed = remove_watch_list_entry(car_number, db_path=db_path)
        if not removed:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Plate {car_number!r} is not on the watch list.",
            )
        return {"deleted": car_number.strip().upper()}

    @app.get("/approved-log", dependencies=[Depends(require_admin_token)])
    def get_approved_log() -> dict[str, Any]:
        entries = read_reservation_lines(output_file=approved_log_file)
        return {"entries": entries, "count": len(entries)}

    return app


def main() -> None:
    """Start the FastAPI Admin Dashboard & Approval server (`uv run parking-admin-api`)."""
    load_dotenv()
    token = get_admin_api_token()
    print(f"Admin Dashboard:  http://{ADMIN_API_HOST}:{ADMIN_API_PORT}/")
    print(f"Swagger API Docs: http://{ADMIN_API_HOST}:{ADMIN_API_PORT}/docs")
    print(f"Bearer token:     {token}")
    uvicorn.run(
        create_admin_app(auto_record_mcp=True), host=ADMIN_API_HOST, port=ADMIN_API_PORT
    )


if __name__ == "__main__":
    main()
