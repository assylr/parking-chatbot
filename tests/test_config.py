from parking_chatbot import config


def test_paths_and_access_levels() -> None:
    assert config.PROJECT_ROOT.is_dir()
    assert config.DOCS_DIR.is_dir()
    assert "public" in config.ACCESS_LEVELS
    assert "internal" in config.ACCESS_LEVELS


def test_model_and_retrieval_defaults() -> None:
    assert config.RETRIEVAL_K > 0
    assert config.MAX_TOOL_ROUNDS > 0
    assert config.EMBEDDING_MODEL
    assert config.CHAT_MODEL
