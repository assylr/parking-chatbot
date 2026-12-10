from datetime import UTC, datetime

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from parking_chatbot.config import CHAT_MODEL, CHAT_TEMPERATURE, MAX_TOOL_ROUNDS
from parking_chatbot.database import (
    check_availability,
    get_operating_hours,
    get_pricing,
)
from parking_chatbot.guardrails import redact_output
from parking_chatbot.reservations import check_reservation_status, submit_reservation
from parking_chatbot.retrieval import search_parking_docs

SYSTEM_PROMPT = """\
You are a friendly, concise customer support assistant for SkyPark Central car park.

Guidelines:
- Respond naturally to brief greetings or thanks without calling tools unnecessarily.
- Choose the right tool for SkyPark Central questions:
  - Use `get_pricing` for parking rates (hourly or daily prices).
  - Use `get_operating_hours` for opening and closing times.
  - Use `check_availability` for current free/available parking spaces.
  - Use `search_parking_docs` for static information (location, directions, facilities, rules, vehicle limits, booking process, payment methods, entry/exit, cancellations, emergencies/night assistance, lost property, FAQs).
  - Use `submit_reservation` to submit a customer's parking reservation request and escalate it to an administrator.
  - Use `check_reservation_status` when a customer asks whether an existing reservation has been approved or declined (accepts reference ID like `RES-0001` OR their vehicle licence plate; if they only give their name, politely ask for their licence plate or reference ID for privacy).
- Reservation collection flow:
  - To book a space, collect all 4 required fields from the customer:
    1. First name
    2. Surname
    3. Car registration number (licence plate)
    4. Reservation period (start date & time and end date & time)
  - Optionally ask if they need a special space type (standard, accessible, EV, motorcycle, family) if relevant; default to 'standard'.
  - Never invent or assume missing customer details. If anything is missing or ambiguous, ask concisely for just the missing details.
  - Convert relative dates like "tomorrow 10am" into explicit 'YYYY-MM-DD HH:MM' timestamps using the current date/time provided below.
  - Once you have all required fields, briefly summarize them and ask the customer to confirm before calling `submit_reservation` (unless they already explicitly confirmed all details).
  - After submitting, clearly tell the customer their reference ID and that the reservation is pending administrator approval.
- Base your answers strictly on tool results. Never guess or make up information not returned by your tools; if a tool doesn't have the answer, say so clearly.
- Politely decline off-topic questions (e.g., weather, nearby restaurants, general trivia) and explain that you can only help with SkyPark Central parking.
"""

TOOLS: list[BaseTool] = [
    search_parking_docs,
    get_pricing,
    get_operating_hours,
    check_availability,
    submit_reservation,
    check_reservation_status,
]


def create_history(now: datetime | None = None) -> list[BaseMessage]:
    """Start a new conversation history with the system prompt and current time."""
    current = (now or datetime.now(tz=UTC)).strftime("%Y-%m-%d %H:%M UTC (%A)")
    prompt = f"{SYSTEM_PROMPT}\nCurrent date and time: {current}\n"
    return [SystemMessage(content=prompt)]


def build_llm(tools: list[BaseTool] = TOOLS) -> Runnable[LanguageModelInput, AIMessage]:
    """Create the chat model with tools bound to it."""
    llm = ChatOpenAI(model=CHAT_MODEL, temperature=CHAT_TEMPERATURE)
    return llm.bind_tools(tools)


def run_turn(
    history: list[BaseMessage],
    user_input: str,
    llm: Runnable[LanguageModelInput, AIMessage],
    tools: list[BaseTool] = TOOLS,
    max_tool_rounds: int = MAX_TOOL_ROUNDS,
) -> str:
    """Process one user message, executing any tool calls, and return the AI reply.

    Mutates `history` in place with the HumanMessage, any intermediate AIMessage /
    ToolMessage pairs, and the final AIMessage.
    """
    tools_by_name = {tool.name: tool for tool in tools}
    history.append(HumanMessage(content=user_input))

    for _ in range(max_tool_rounds):
        response = llm.invoke(history)
        history.append(response)

        if not response.tool_calls:
            safe_reply = redact_output(str(response.content))
            if safe_reply != str(response.content):
                history[-1] = AIMessage(content=safe_reply)
            return safe_reply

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

    fallback = (
        "I'm sorry, I wasn't able to finish processing your request. "
        "Please try rephrasing your question."
    )
    history.append(AIMessage(content=fallback))
    return fallback
