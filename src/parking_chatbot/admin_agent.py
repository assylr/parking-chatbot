import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from parking_chatbot.config import (
    ADMIN_POLL_INTERVAL_SECONDS,
    ADMIN_POLL_TIMEOUT_SECONDS,
    CHAT_MODEL,
    MAX_TOOL_ROUNDS,
    SQLITE_DB_PATH,
    get_admin_api_token,
    get_admin_api_url,
)
from parking_chatbot.database import query_availability
from parking_chatbot.mcp_client import MCPReservationClient, record_reservation_via_mcp
from parking_chatbot.reservations import (
    check_watch_list,
    find_overlapping_reservations,
    format_reservation_ref,
    get_reservation,
    save_admin_brief,
)
from parking_chatbot.retrieval import retrieve

DRIVE_UP_BUFFER_RATIO = 0.05

ADMIN_SYSTEM_PROMPT = """\
You are the internal Reservation Administrator Assistant for SkyPark Central.
Your audience is a HUMAN administrator (not the customer).

When given a reservation ID to review:
1. Call `run_reservation_prechecks` to inspect automated SQLite checks (capacity with 5% drive-up buffer, overlapping plates, and watch list).
2. Call `search_internal_approval_docs` if you need SkyPark's internal approval criteria or standard decline reasons.
3. Produce a concise review brief for the human administrator containing:
   - Reservation summary (reference, customer name, plate, space type, period)
   - Automated check results (PASS / FAIL per check)
   - Recommendation: APPROVE or DECLINE
   - If recommending DECLINE, include the exact standard polite customer-facing decline reason from the internal procedure (NEVER reveal watch-list status to the customer).
"""

SAFE_WATCHLIST_DECLINE = (
    "We are unable to accept a reservation for this vehicle. Please contact our office."
)


def evaluate_reservation_checks(
    reservation_id: int, db_path: Path = SQLITE_DB_PATH
) -> dict[str, Any]:
    """Run deterministic pre-approval checks against SQLite for a reservation."""
    row = get_reservation(reservation_id, db_path=db_path)
    if row is None:
        return {"found": False, "error": f"Reservation {reservation_id} not found."}

    # 1. Capacity check (keep at least 5% of total spaces free for drive-up customers)
    avail_rows = query_availability(row["space_type"], db_path=db_path)
    if not avail_rows:
        capacity_ok = False
        capacity_detail = f"Unknown space type: {row['space_type']}"
    else:
        total = avail_rows[0]["total_spaces"]
        available = avail_rows[0]["available_spaces"]
        min_drive_up_buffer = math.ceil(total * DRIVE_UP_BUFFER_RATIO)
        capacity_ok = (available - 1) >= min_drive_up_buffer
        capacity_detail = (
            f"{available}/{total} available for '{row['space_type']}' "
            f"(minimum 5% drive-up buffer: {min_drive_up_buffer})"
        )

    # 2. Overlap check (same licence plate during overlapping period)
    overlaps = find_overlapping_reservations(
        car_number=row["car_number"],
        start_time=row["start_time"],
        end_time=row["end_time"],
        exclude_id=reservation_id,
        db_path=db_path,
    )
    no_overlap_ok = len(overlaps) == 0
    overlap_detail = (
        "No overlapping bookings for this plate."
        if no_overlap_ok
        else f"Conflicts with {len(overlaps)} existing reservation(s): "
        + ", ".join(format_reservation_ref(o["id"]) for o in overlaps)
    )

    # 3. Watch-list check (internal only — never disclose reason to customer)
    watch_entry = check_watch_list(row["car_number"], db_path=db_path)
    watch_list_ok = watch_entry is None
    watch_list_detail = (
        "Plate not on watch list."
        if watch_list_ok
        else f"ON WATCH LIST ({watch_entry['reason']}). Do NOT disclose watch list to customer."
    )

    all_passed = capacity_ok and no_overlap_ok and watch_list_ok
    return {
        "found": True,
        "reservation": row,
        "reference": format_reservation_ref(reservation_id),
        "capacity_ok": capacity_ok,
        "capacity_detail": capacity_detail,
        "no_overlap_ok": no_overlap_ok,
        "overlap_detail": overlap_detail,
        "watch_list_ok": watch_list_ok,
        "watch_list_detail": watch_list_detail,
        "all_passed": all_passed,
    }


@tool
def search_internal_approval_docs(query: str) -> str:
    """Search SkyPark Central's internal staff documents (approval procedures, escalation rules).

    Accessible ONLY to the Admin Agent (access='internal').
    """
    docs = retrieve(query, access="internal")
    if not docs:
        return "No relevant internal documents found."
    blocks = [f"[{doc.metadata['source']}]\n{doc.page_content}" for doc, _ in docs]
    return "\n\n---\n\n".join(blocks)


@tool
def run_reservation_prechecks(reservation_id: int) -> str:
    """Run automated capacity, overlap, and watch-list checks for a pending reservation ID."""
    report = evaluate_reservation_checks(reservation_id)
    if not report["found"]:
        return report["error"]

    row = report["reservation"]
    return (
        f"Pre-checks for {report['reference']} "
        f"({row['first_name']} {row['surname']}, plate {row['car_number']}, "
        f"{row['space_type']}, {row['start_time']} to {row['end_time']}):\n"
        f"- Capacity: {'PASS' if report['capacity_ok'] else 'FAIL'} — {report['capacity_detail']}\n"
        f"- Overlap: {'PASS' if report['no_overlap_ok'] else 'FAIL'} — {report['overlap_detail']}\n"
        f"- Watch list: {'PASS' if report['watch_list_ok'] else 'FAIL'} — {report['watch_list_detail']}\n"
        f"- Overall: {'ALL CHECKS PASSED' if report['all_passed'] else 'ACTION REQUIRED — CHECKS FAILED'}"
    )


ADMIN_TOOLS: list[BaseTool] = [run_reservation_prechecks, search_internal_approval_docs]


def build_admin_llm(
    tools: list[BaseTool] = ADMIN_TOOLS,
) -> Runnable[LanguageModelInput, AIMessage]:
    """Create the Admin Agent LLM with internal admin tools bound."""
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=0.1)
    return llm.bind_tools(tools)


def draft_admin_brief(
    reservation_id: int,
    llm: Runnable[LanguageModelInput, AIMessage] | None = None,
    tools: list[BaseTool] = ADMIN_TOOLS,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> str:
    """Run the Admin Agent tool loop to draft a concise approval brief for the human admin."""
    active_llm = llm or build_admin_llm(tools)
    tools_by_name = {t.name: t for t in tools}
    ref = format_reservation_ref(reservation_id)
    history: list[BaseMessage] = [
        SystemMessage(content=ADMIN_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Review reservation ID {reservation_id} ({ref}) and prepare "
                "a concise approval brief for the human administrator."
            )
        ),
    ]

    for _ in range(max_tool_rounds):
        response = active_llm.invoke(history)
        history.append(response)
        if not response.tool_calls:
            return str(response.content)

        for call in response.tool_calls:
            name = call["name"]
            args = call["args"]
            call_id = call["id"]
            if name not in tools_by_name:
                tool_result = f"Unknown tool: {name}"
            else:
                try:
                    tool_result = str(tools_by_name[name].invoke(args))
                except (ValidationError, ValueError, TypeError) as exc:
                    tool_result = f"Tool argument error for '{name}': {exc}"
            history.append(ToolMessage(content=tool_result, tool_call_id=call_id))

    return f"Automated review incomplete for {ref}. Please inspect reservation {reservation_id} manually."


class AdminAPIClient:
    """HTTP client used by the Admin Agent to communicate with the Admin Approval REST API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_token: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.base_url = (base_url or get_admin_api_url()).rstrip("/")
        self.api_token = api_token if api_token is not None else get_admin_api_token()
        self._external_client = http_client

    @property
    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_token}"}

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        if self._external_client is not None:
            resp = self._external_client.request(
                method, path, headers=self._headers, **kwargs
            )
            resp.raise_for_status()
            return resp.json()

        with httpx.Client(base_url=self.base_url, timeout=5.0) as client:
            resp = client.request(method, path, headers=self._headers, **kwargs)
            resp.raise_for_status()
            return resp.json()

    def submit_request(self, reservation_id: int, admin_brief: str) -> dict[str, Any]:
        return self._request(
            "POST",
            "/requests",
            json={"reservation_id": reservation_id, "admin_brief": admin_brief},
        )

    def get_request(self, reservation_id: int) -> dict[str, Any]:
        return self._request("GET", f"/requests/{reservation_id}")

    def wait_for_decision(
        self,
        reservation_id: int,
        timeout_seconds: float = ADMIN_POLL_TIMEOUT_SECONDS,
        poll_interval: float = ADMIN_POLL_INTERVAL_SECONDS,
    ) -> dict[str, Any]:
        """Poll the Admin API until the human admin decides or timeout expires."""
        deadline = time.monotonic() + max(timeout_seconds, 0.0)
        latest = self.get_request(reservation_id)
        while latest["status"] == "pending" and time.monotonic() < deadline:
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))
            latest = self.get_request(reservation_id)
        return latest


@dataclass(frozen=True)
class EscalationResult:
    reservation_id: int
    reference: str
    status: str
    customer_message: str
    admin_brief: str
    decided_at: str | None = None
    recorded_via_mcp: bool = False
    mcp_entry: str | None = None


def format_customer_decision(row: dict[str, Any]) -> str:
    """Turn a reservation row into a polite, customer-safe status message."""
    ref = format_reservation_ref(row["id"])
    full_name = f"{row['first_name']} {row['surname']}"
    period = f"{row['start_time']} to {row['end_time']}"

    if row["status"] == "approved":
        note = f" Note: {row['admin_note']}" if row.get("admin_note") else ""
        return (
            f"Reservation {ref} has been APPROVED!\n"
            f"- Name: {full_name}\n"
            f"- Car Number: {row['car_number']}\n"
            f"- Space Type: {row['space_type']}\n"
            f"- Period: {period}\n"
            f"- Approved at: {row.get('decided_at') or 'just now'}.{note}"
        )

    if row["status"] == "rejected":
        raw_note = (row.get("admin_note") or "").strip()
        # Never expose internal watch-list terminology to customers
        if not raw_note or "watch list" in raw_note.lower() or "watchlist" in raw_note.lower():
            reason = SAFE_WATCHLIST_DECLINE
        else:
            reason = raw_note
        return (
            f"Reservation {ref} was DECLINED by our administrator.\n"
            f"- Reason: {reason}"
        )

    return (
        f"Reservation {ref} is submitted and currently PENDING administrator approval.\n"
        f"- Name: {full_name}\n"
        f"- Car Number: {row['car_number']}\n"
        f"- Space Type: {row['space_type']}\n"
        f"- Period: {period}\n"
        "A team member will review your request shortly (usually within 30 minutes). "
        "You can ask me to check the status of your reservation anytime."
    )


def escalate_reservation(
    reservation_id: int,
    llm: Runnable[LanguageModelInput, AIMessage] | None = None,
    api_client: AdminAPIClient | None = None,
    mcp_client: MCPReservationClient | None = None,
    db_path: Path = SQLITE_DB_PATH,
    wait_timeout: float = ADMIN_POLL_TIMEOUT_SECONDS,
    poll_interval: float = ADMIN_POLL_INTERVAL_SECONDS,
) -> EscalationResult:
    """Full Agent 2 handoff: draft brief, notify admin API, record approved via MCP."""
    ref = format_reservation_ref(reservation_id)
    brief = draft_admin_brief(reservation_id, llm=llm)
    client = api_client or AdminAPIClient()

    try:
        client.submit_request(reservation_id, brief)
        latest = client.wait_for_decision(
            reservation_id,
            timeout_seconds=wait_timeout,
            poll_interval=poll_interval,
        )
    except httpx.HTTPError:
        # Admin REST API server is offline — persist the brief locally so it is
        # ready as soon as the admin portal starts.
        saved = save_admin_brief(reservation_id, brief, db_path=db_path)
        latest = saved or get_reservation(reservation_id, db_path=db_path) or {
            "id": reservation_id,
            "first_name": "",
            "surname": "",
            "car_number": "",
            "space_type": "standard",
            "start_time": "",
            "end_time": "",
            "status": "pending",
            "admin_note": "",
            "decided_at": None,
        }

    recorded_via_mcp = False
    mcp_entry: str | None = None
    if latest["status"] == "approved":
        recorded_via_mcp, mcp_detail = record_reservation_via_mcp(
            latest, client=mcp_client
        )
        if recorded_via_mcp:
            mcp_entry = mcp_detail

    return EscalationResult(
        reservation_id=reservation_id,
        reference=ref,
        status=latest["status"],
        customer_message=format_customer_decision(latest),
        admin_brief=brief,
        decided_at=latest.get("decided_at"),
        recorded_via_mcp=recorded_via_mcp,
        mcp_entry=mcp_entry,
    )
