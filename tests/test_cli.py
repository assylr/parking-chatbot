from unittest.mock import MagicMock

from parking_chatbot import cli


def test_cli_runs_turns_and_exits(monkeypatch, capsys) -> None:
    inputs = iter(["", "Hello", "quit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "build_llm", lambda: "fake-llm")
    monkeypatch.setattr(cli, "create_history", list)
    mock_run_turn = MagicMock(return_value="Hi there!")
    monkeypatch.setattr(cli, "run_turn", mock_run_turn)

    cli.main()

    mock_run_turn.assert_called_once_with([], "Hello", "fake-llm")
    captured = capsys.readouterr().out
    assert "AI: Hi there!" in captured


def test_cli_handles_eof_gracefully(monkeypatch) -> None:
    def raise_eof(_: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", raise_eof)
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "build_llm", lambda: "fake-llm")
    monkeypatch.setattr(cli, "create_history", list)

    cli.main()
