"""LangGraph orchestration unifying all 4 stages of SkyPark Central Chatbot.

Graph structure:
    START
      │
      ▼
    chatbot  (Stage 1: RAG + SQL tools + Presidio guardrails + reservation collection)
      │
      ├── [no new booking] ─────────────────────────────────────► END
      │
      ▼ [new pending reservation]
    admin_approval  (Stage 2: Admin Agent internal docs/checks + Human Admin REST API)
      │
      ├── [rejected or still pending] ──────────────────────────► END
      │
      ▼ [approved]
    mcp_recording  (Stage 3: Secured MCP server writes ANPR log line)
      │
      ▼
     END
"""

from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import httpx
from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph

from parking_chatbot.admin_agent import (
    ADMIN_TOOLS,
    AdminAPIClient,
    draft_admin_brief,
    format_customer_decision,
)
from parking_chatbot.agent import TOOLS, build_llm, create_history, run_turn
from parking_chatbot.config import (
    ADMIN_POLL_INTERVAL_SECONDS,
    ADMIN_POLL_TIMEOUT_SECONDS,
    SQLITE_DB_PATH,
)
from parking_chatbot.guardrails import redact_output
from parking_chatbot.mcp_client import MCPReservationClient, record_reservation_via_mcp
from parking_chatbot.reservations import (
    capture_reservations_for_graph,
    get_reservation,
    save_admin_brief,
)


class ParkingGraphState(TypedDict):
    """Shared state passed across all LangGraph workflow nodes."""

    messages: Annotated[list[BaseMessage], add_messages]
    user_input: str
    reply: str
    pending_reservation_id: int | None
    admin_status: str | None
    admin_brief: str | None
    mcp_recorded: bool
    mcp_entry: str | None


def route_after_chatbot(
    state: ParkingGraphState,
) -> Literal["admin_approval", "__end__"]:
    """Escalate to admin_approval only when this turn created a new booking."""
    if state.get("pending_reservation_id") is not None:
        return "admin_approval"
    return END


def route_after_admin(
    state: ParkingGraphState,
) -> Literal["mcp_recording", "__end__"]:
    """Invoke the MCP recording node only after human administrator approval."""
    if state.get("admin_status") == "approved":
        return "mcp_recording"
    return END


def build_parking_graph(
    customer_llm: Runnable[LanguageModelInput, AIMessage] | None = None,
    admin_llm: Runnable[LanguageModelInput, AIMessage] | None = None,
    customer_tools: list[BaseTool] = TOOLS,
    admin_tools: list[BaseTool] = ADMIN_TOOLS,
    admin_api_client: AdminAPIClient | None = None,
    mcp_client: MCPReservationClient | None = None,
    db_path: Path = SQLITE_DB_PATH,
    admin_wait_timeout: float = ADMIN_POLL_TIMEOUT_SECONDS,
    admin_poll_interval: float = ADMIN_POLL_INTERVAL_SECONDS,
    checkpointer: Any = None,
) -> CompiledStateGraph:
    """Compile the unified LangGraph StateGraph for the full parking pipeline."""
    active_customer_llm = customer_llm or build_llm(customer_tools)

    def chatbot_node(state: ParkingGraphState) -> dict[str, Any]:
        existing = list(state.get("messages", []))
        history = existing if existing else create_history()
        before_len = len(history)

        with capture_reservations_for_graph() as created_ids:
            reply = run_turn(
                history=history,
                user_input=state["user_input"],
                llm=active_customer_llm,
                tools=customer_tools,
            )

        new_messages = history[before_len:] if existing else history
        pending_id = created_ids[-1] if created_ids else None
        return {
            "messages": new_messages,
            "reply": reply,
            "pending_reservation_id": pending_id,
            "admin_status": None,
            "admin_brief": None,
            "mcp_recorded": False,
            "mcp_entry": None,
        }

    def admin_approval_node(state: ParkingGraphState) -> dict[str, Any]:
        reservation_id = state["pending_reservation_id"]
        assert reservation_id is not None

        brief = draft_admin_brief(
            reservation_id=reservation_id,
            llm=admin_llm,
            tools=admin_tools,
        )
        client = admin_api_client or AdminAPIClient()

        try:
            client.submit_request(reservation_id, brief)
            latest = client.wait_for_decision(
                reservation_id,
                timeout_seconds=admin_wait_timeout,
                poll_interval=admin_poll_interval,
            )
        except httpx.HTTPError:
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

        customer_msg = redact_output(format_customer_decision(latest))
        return {
            "messages": [AIMessage(content=customer_msg)],
            "reply": customer_msg,
            "admin_status": latest["status"],
            "admin_brief": brief,
        }

    def mcp_recording_node(state: ParkingGraphState) -> dict[str, Any]:
        reservation_id = state["pending_reservation_id"]
        assert reservation_id is not None

        row = get_reservation(reservation_id, db_path=db_path)
        if row is None:
            return {"mcp_recorded": False, "mcp_entry": None}

        recorded, detail = record_reservation_via_mcp(row, client=mcp_client)
        updated_reply = state["reply"]
        if recorded:
            updated_reply = (
                f"{updated_reply}\n"
                "Your booking has been registered in the ANPR entry log."
            )
        return {
            "mcp_recorded": recorded,
            "mcp_entry": detail if recorded else None,
            "reply": updated_reply,
        }

    workflow = StateGraph(ParkingGraphState)
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("admin_approval", admin_approval_node)
    workflow.add_node("mcp_recording", mcp_recording_node)

    workflow.add_edge(START, "chatbot")
    workflow.add_conditional_edges(
        "chatbot",
        route_after_chatbot,
        {"admin_approval": "admin_approval", END: END},
    )
    workflow.add_conditional_edges(
        "admin_approval",
        route_after_admin,
        {"mcp_recording": "mcp_recording", END: END},
    )
    workflow.add_edge("mcp_recording", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return workflow.compile(checkpointer=active_checkpointer)


def run_graph_turn(
    graph: CompiledStateGraph,
    user_input: str,
    thread_id: str = "default",
) -> dict[str, Any]:
    """Execute one conversational turn through the compiled LangGraph pipeline."""
    return graph.invoke(
        {"user_input": user_input},
        config={"configurable": {"thread_id": thread_id}},
    )
