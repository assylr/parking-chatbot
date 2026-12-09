import sys

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.tools import tool

from parking_chatbot.config import ACCESS_LEVELS, RETRIEVAL_K
from parking_chatbot.guardrails import redact_rag_context
from parking_chatbot.vectorstore import get_vector_store


def retrieve(
    query: str, k: int = RETRIEVAL_K, access: str = "public"
) -> list[tuple[Document, float]]:
    """Return the k chunks closest to the query, with their L2 distance (lower = closer)."""
    # access is interpolated into the filter expression, so only allow known values
    if access not in ACCESS_LEVELS:
        raise ValueError(
            f"Unknown access level {access!r}, expected one of {ACCESS_LEVELS}"
        )

    vector_store = get_vector_store()
    return vector_store.similarity_search_with_score(
        query, k=k, expr=f'access == "{access}"'
    )


@tool
def search_parking_docs(query: str) -> str:
    """Search the public parking knowledge base for static information.

    Use this tool for questions about the car park location, directions,
    facilities, parking rules, vehicle restrictions, booking process,
    payment methods, entry/exit, cancellations, emergencies, night assistance,
    lost property, or FAQs.
    """
    docs = retrieve(query, access="public")
    if not docs:
        return "No relevant documents found."

    blocks = [
        f"[{doc.metadata['source']}]\n{redact_rag_context(doc.page_content)}"
        for doc, _ in docs
    ]
    return "\n\n---\n\n".join(blocks)


def main() -> None:
    """Interactive retrieval check: `python -m parking_chatbot.retrieval [access]`."""
    load_dotenv()
    access = sys.argv[1] if len(sys.argv) > 1 else "public"
    print(f"Searching {access!r} docs. Empty line to quit.\n")

    while query := input("Query: ").strip():
        for doc, score in retrieve(query, access=access):
            heading = doc.page_content.splitlines()[0]
            print(f"  {score:.3f}  {doc.metadata['source']:<45} {heading}")
        print()


if __name__ == "__main__":
    main()
