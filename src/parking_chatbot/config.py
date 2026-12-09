from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
ACCESS_LEVELS = ["public", "internal"]
EMBEDDING_MODEL = "text-embedding-3-small"
MILVUS_URI = str(PROJECT_ROOT / "data" / "milvus.db")
MILVUS_COLLECTION = "parking_docs"
RETRIEVAL_K = 3
SQLITE_DB_PATH = PROJECT_ROOT / "data" / "parking.db"

CHAT_MODEL = "gpt-4o-mini"
CHAT_TEMPERATURE = 0.2
MAX_TOOL_ROUNDS = 5
