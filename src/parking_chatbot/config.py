import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
ACCESS_LEVELS = ["public", "internal"]
EMBEDDING_MODEL = "text-embedding-3-small"
MILVUS_URI = os.getenv("MILVUS_URI", str(PROJECT_ROOT / "data" / "milvus.db"))
MILVUS_COLLECTION = "parking_docs"
RETRIEVAL_K = 3
SQLITE_DB_PATH = PROJECT_ROOT / "data" / "parking.db"

CHAT_MODEL = "gpt-4o-mini"
CHAT_TEMPERATURE = 0.2
MAX_TOOL_ROUNDS = 5

ADMIN_API_HOST = "127.0.0.1"
ADMIN_API_PORT = 8001
ADMIN_POLL_INTERVAL_SECONDS = 3.0
ADMIN_POLL_TIMEOUT_SECONDS = 30.0

MCP_SERVER_HOST = "127.0.0.1"
MCP_SERVER_PORT = 8002
APPROVED_RESERVATIONS_FILE = PROJECT_ROOT / "data" / "approved_reservations.txt"


def get_admin_api_url() -> str:
    return os.getenv("ADMIN_API_URL", f"http://{ADMIN_API_HOST}:{ADMIN_API_PORT}")


def get_admin_api_token() -> str:
    return os.getenv("ADMIN_API_TOKEN", "dev-admin-token")


def get_mcp_server_url() -> str:
    return os.getenv("MCP_SERVER_URL", f"http://{MCP_SERVER_HOST}:{MCP_SERVER_PORT}")


def get_mcp_api_token() -> str:
    return os.getenv("MCP_API_TOKEN", "dev-mcp-token")
