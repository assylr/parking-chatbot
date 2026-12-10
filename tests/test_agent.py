from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from parking_chatbot.agent import create_history, run_turn


class FakeLLM:
    """Scripted stand-in for a tool-bound LLM."""

    def __init__(self, responses: list[AIMessage]) -> None:
        self._responses = list(responses)
        self.calls: list[list[BaseMessage]] = []

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(list(messages))
        return self._responses.pop(0)


@tool
def dummy_search(query: str) -> str:
    """Return canned search results for testing."""
    return f"Result for: {query}"


def test_run_turn_direct_answer() -> None:
    llm = FakeLLM([AIMessage(content="Hello! How can I help?")])
    history = create_history()

    reply = run_turn(history, "Hi", llm, tools=[dummy_search])

    assert reply == "Hello! How can I help?"
    assert isinstance(history[-2], HumanMessage)
    assert isinstance(history[-1], AIMessage)


def test_run_turn_executes_tool_call() -> None:
    llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "dummy_search", "args": {"query": "payment"}, "id": "call_1"}
                ],
            ),
            AIMessage(content="We accept cards."),
        ]
    )
    history = create_history()

    reply = run_turn(history, "How can I pay?", llm, tools=[dummy_search])

    assert reply == "We accept cards."
    tool_messages = [m for m in history if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].tool_call_id == "call_1"
    assert tool_messages[0].content == "Result for: payment"


def test_run_turn_handles_unknown_tool_gracefully() -> None:
    llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "nonexistent_tool", "args": {}, "id": "call_x"}],
            ),
            AIMessage(content="Sorry, let me try another way."),
        ]
    )
    history = create_history()

    reply = run_turn(history, "Test", llm, tools=[dummy_search])

    assert reply == "Sorry, let me try another way."
    tool_messages = [m for m in history if isinstance(m, ToolMessage)]
    assert "Unknown tool: nonexistent_tool" in tool_messages[0].content


def test_run_turn_respects_max_tool_rounds() -> None:
    looping_msg = AIMessage(
        content="",
        tool_calls=[{"name": "dummy_search", "args": {"query": "loop"}, "id": "call_loop"}],
    )
    llm = FakeLLM([looping_msg, looping_msg])
    history = create_history()

    reply = run_turn(history, "Loop forever", llm, tools=[dummy_search], max_tool_rounds=2)

    assert "rephrasing" in reply.lower()
    assert "Result for: loop" not in reply
    assert len(llm.calls) == 2


def test_run_turn_redacts_contact_pii_in_final_reply() -> None:
    llm = FakeLLM([AIMessage(content="Call +1 555-0198 or email leak@mailbox.example.")])
    history = create_history()

    reply = run_turn(history, "Who can I call?", llm, tools=[dummy_search])

    assert "555-0198" not in reply
    assert "leak@mailbox.example" not in reply
    assert "[REDACTED_PHONE]" in reply
    assert "[REDACTED_EMAIL]" in reply


def test_run_turn_handles_malformed_tool_args_without_crashing() -> None:
    """Regression: malformed LLM tool arguments feed an error ToolMessage back."""
    llm = FakeLLM(
        [
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "dummy_search", "args": {"wrong_key": 123}, "id": "call_bad"}
                ],
            ),
            AIMessage(content="Let me re-check that for you."),
        ]
    )
    history = create_history()

    reply = run_turn(history, "Search something", llm, tools=[dummy_search])

    assert reply == "Let me re-check that for you."
    tool_messages = [m for m in history if isinstance(m, ToolMessage)]
    assert "Tool argument error" in tool_messages[0].content
