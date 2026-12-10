from unittest.mock import MagicMock

from parking_chatbot import cli


def test_cli_runs_turns_and_exits(monkeypatch, capsys) -> None:
    inputs = iter(["", "Hello", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "build_parking_graph", lambda: "fake-graph")
    mock_run = MagicMock(return_value={"reply": "Hi there!"})
    monkeypatch.setattr(cli, "run_graph_turn", mock_run)

    cli.main()

    mock_run.assert_called_once()
    args, kwargs = mock_run.call_args
    assert args == ("fake-graph", "Hello")
    assert "thread_id" in kwargs
    captured = capsys.readouterr().out
    assert "AI: Hi there!" in captured


def test_cli_handles_eof_gracefully(monkeypatch) -> None:
    def raise_eof(_: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "build_parking_graph", lambda: "fake-graph")

    cli.main()
