import secrets
from pathlib import Path
from typing import Annotated, Literal

import uvicorn
from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, Field

from parking_chatbot.config import (
    ADMIN_API_HOST,
    ADMIN_API_PORT,
    SQLITE_DB_PATH,
    get_admin_api_token,
)
from parking_chatbot.mcp_client import MCPReservationClient, record_reservation_via_mcp
from parking_chatbot.reservations import (
    format_reservation_ref,
    get_reservation,
    list_reservations,
    save_admin_brief,
    update_reservation_decision,
)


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


def _to_response(row: dict) -> ReservationResponse:
    return ReservationResponse(
        reference=format_reservation_ref(row["id"]),
        **row,
    )


def create_admin_app(
    db_path: Path = SQLITE_DB_PATH,
    api_token: str | None = None,
    mcp_client: MCPReservationClient | None = None,
    auto_record_mcp: bool = False,
) -> FastAPI:
    """Create the FastAPI app for human-in-the-loop reservation approval."""
    app = FastAPI(
        title="SkyPark Central — Admin Approval API",
        description=(
            "Human-in-the-loop administrator portal for reviewing and approving "
            "or declining parking reservation requests."
        ),
        version="1.0.0",
    )
    bearer_scheme = HTTPBearer(auto_error=False)

    def require_admin_token(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    ) -> None:
        expected = api_token if api_token is not None else get_admin_api_token()
        if creds is None or not secrets.compare_digest(creds.credentials, expected):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing admin Bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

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
        assert updated is not None
        if payload.decision == "approved" and (mcp_client is not None or auto_record_mcp):
            record_reservation_via_mcp(updated, client=mcp_client)
        return _to_response(updated)

    return app


def main() -> None:
    """Start the FastAPI Admin Approval server (`uv run parking-admin-api`)."""
    load_dotenv()
    token = get_admin_api_token()
    print(f"Starting Admin Approval API at http://{ADMIN_API_HOST}:{ADMIN_API_PORT}")
    print(f"Interactive Swagger UI: http://{ADMIN_API_HOST}:{ADMIN_API_PORT}/docs")
    print(f"Bearer token: {token}")
    uvicorn.run(
        create_admin_app(auto_record_mcp=True), host=ADMIN_API_HOST, port=ADMIN_API_PORT
    )


if __name__ == "__main__":
    main()
