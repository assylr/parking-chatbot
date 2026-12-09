from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document

from parking_chatbot import ingest


def test_add_heading_context_prepends_hierarchy() -> None:
    doc = Document(page_content="Body text.", metadata={"h1": "About", "h2": "Security"})
    ingest.add_heading_context(doc)
    assert doc.page_content == "About > Security\nBody text."


def test_load_chunks_tags_access_and_uniform_metadata() -> None:
    chunks = ingest.load_chunks()

    assert len(chunks) > 0
    access_values = {chunk.metadata["access"] for chunk in chunks}
    assert access_values == {"public", "internal"}
    for chunk in chunks:
        assert {"h1", "h2", "source", "access"}.issubset(chunk.metadata.keys())
        assert chunk.metadata["source"].startswith(f"{chunk.metadata['access']}/")


def test_ingest_rebuilds_vector_store(monkeypatch) -> None:
    fake_chunks = [Document(page_content="chunk 1"), Document(page_content="chunk 2")]
    fake_store = MagicMock()
    monkeypatch.setattr(ingest, "load_chunks", lambda: fake_chunks)
    get_store = MagicMock(return_value=fake_store)
    monkeypatch.setattr(ingest, "get_vector_store", get_store)

    count = ingest.ingest()

    assert count == 2
    get_store.assert_called_once_with(drop_old=True)
    fake_store.add_documents.assert_called_once_with(fake_chunks)


def test_ingest_does_not_drop_store_when_load_fails(monkeypatch) -> None:
    def fail() -> list[Document]:
        raise FileNotFoundError("missing docs")

    get_store = MagicMock()
    monkeypatch.setattr(ingest, "load_chunks", fail)
    monkeypatch.setattr(ingest, "get_vector_store", get_store)

    with pytest.raises(FileNotFoundError):
        ingest.ingest()
    get_store.assert_not_called()
