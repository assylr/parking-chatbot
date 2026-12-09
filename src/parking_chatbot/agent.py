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

from parking_chatbot.config import CHAT_MODEL, CHAT_TEMPERATURE, MAX_TOOL_ROUNDS
from parking_chatbot.database import (
    check_availability,
    get_operating_hours,
    get_pricing,
)
from parking_chatbot.retrieval import search_parking_docs

SYSTEM_PROMPT = """\
You are a friendly, concise customer support assistant for SkyPark Central car park.

Guidelines:
- Respond naturally to brief greetings or thanks without calling tools unnecessarily.
- Choose the right tool for SkyPark Central questions:
  - Use `get_pricing` for parking rates (hourly or daily prices).
  - Use `get_operating_hours` for opening and closing times.
  - Use `check_availability` for current free/available parking spaces.
  - Use `search_parking_docs` for static information (location, directions, facilities, rules, vehicle limits, booking process, payment methods, entry/exit, cancellations, FAQs).
- Base your answers strictly on tool results. Never guess or make up information not returned by your tools; if a tool doesn't have the answer, say so clearly.
- Politely decline off-topic questions (e.g., weather, nearby restaurants, general trivia) and explain that you can only help with SkyPark Central parking.
"""

TOOLS: list[BaseTool] = [
    search_parking_docs,
    get_pricing,
    get_operating_hours,
    check_availability,
]


def create_history() -> list[BaseMessage]:
    """Start a new conversation history with the system prompt."""
    return [SystemMessage(content=SYSTEM_PROMPT)]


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
            return str(response.content)

        for call in response.tool_calls:
            name = call["name"]
            args = call["args"]
            call_id = call["id"]

            if name not in tools_by_name:
                tool_result = f"Unknown tool: {name}"
            else:
                tool_result = str(tools_by_name[name].invoke(args))

            history.append(ToolMessage(content=tool_result, tool_call_id=call_id))

    fallback = (
        "I'm sorry, I wasn't able to finish processing your request. "
        "Please try rephrasing your question."
    )
    history.append(AIMessage(content=fallback))
    return fallback
