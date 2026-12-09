from unittest.mock import MagicMock

from parking_chatbot import config, vectorstore


def test_get_vector_store_defaults(monkeypatch) -> None:
    fake_embeddings_cls = MagicMock(return_value="fake-embeddings")
    fake_milvus_cls = MagicMock(return_value="fake-store")
    monkeypatch.setattr(vectorstore, "OpenAIEmbeddings", fake_embeddings_cls)
    monkeypatch.setattr(vectorstore, "Milvus", fake_milvus_cls)

    store = vectorstore.get_vector_store()

    assert store == "fake-store"
    fake_embeddings_cls.assert_called_once_with(model=config.EMBEDDING_MODEL)
    fake_milvus_cls.assert_called_once_with(
        embedding_function="fake-embeddings",
        connection_args={"uri": config.MILVUS_URI},
        collection_name=config.MILVUS_COLLECTION,
        drop_old=False,
    )


def test_get_vector_store_drop_old(monkeypatch) -> None:
    monkeypatch.setattr(vectorstore, "OpenAIEmbeddings", MagicMock())
    fake_milvus_cls = MagicMock()
    monkeypatch.setattr(vectorstore, "Milvus", fake_milvus_cls)

    vectorstore.get_vector_store(drop_old=True)

    assert fake_milvus_cls.call_args.kwargs["drop_old"] is True
