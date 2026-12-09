from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from parking_chatbot import retrieval


def test_retrieve_rejects_unknown_access(monkeypatch) -> None:
    get_store = MagicMock()
    monkeypatch.setattr(retrieval, "get_vector_store", get_store)

    with pytest.raises(ValueError, match="Unknown access level"):
        retrieval.retrieve("test query", access="admin")

    get_store.assert_not_called()


def test_retrieve_applies_access_filter(monkeypatch) -> None:
    expected = [(Document(page_content="info", metadata={"source": "public/about.md"}), 0.5)]
    fake_store = MagicMock()
    fake_store.similarity_search_with_score.return_value = expected
    monkeypatch.setattr(retrieval, "get_vector_store", lambda: fake_store)

    results = retrieval.retrieve("spaces", k=2, access="public")

    assert results == expected
    fake_store.similarity_search_with_score.assert_called_once_with(
        "spaces", k=2, expr='access == "public"'
    )


def test_search_parking_docs_formats_public_results(monkeypatch) -> None:
    mock_retrieve = MagicMock(
        return_value=[
            (Document(page_content="Chunk A", metadata={"source": "public/a.md"}), 0.4),
            (Document(page_content="Chunk B", metadata={"source": "public/b.md"}), 0.6),
        ]
    )
    monkeypatch.setattr(retrieval, "retrieve", mock_retrieve)

    output = retrieval.search_parking_docs.invoke({"query": "payment"})

    mock_retrieve.assert_called_once_with("payment", access="public")
    assert output == "[public/a.md]\nChunk A\n\n---\n\n[public/b.md]\nChunk B"


def test_search_parking_docs_handles_empty_results(monkeypatch) -> None:
    monkeypatch.setattr(retrieval, "retrieve", MagicMock(return_value=[]))

    output = retrieval.search_parking_docs.invoke({"query": "anything"})

    assert output == "No relevant documents found."


def test_search_parking_docs_redacts_pii_before_returning(monkeypatch) -> None:
    leaked_doc = Document(
        page_content="Call Daniel Kowalski on +1 555-0198 or daniel.kowalski.home@mailbox.example.",
        metadata={"source": "public/faq.md"},
    )
    monkeypatch.setattr(retrieval, "retrieve", MagicMock(return_value=[(leaked_doc, 0.5)]))

    output = retrieval.search_parking_docs.invoke({"query": "night contact"})

    assert "Daniel Kowalski" not in output
    assert "555-0198" not in output
    assert "daniel.kowalski.home@mailbox.example" not in output
    assert "[REDACTED_PERSON]" in output
    assert "[REDACTED_PHONE]" in output
    assert "[REDACTED_EMAIL]" in output
