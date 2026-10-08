from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

from parking_chatbot.config import DOCS_DIR
from parking_chatbot.vectorstore import get_vector_store

ACCESS_LEVELS = ["public", "internal"]
HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2")]

markdown_splitter = MarkdownHeaderTextSplitter(HEADERS_TO_SPLIT_ON)


def add_heading_context(chunk: Document) -> None:
    """Prepend the heading path so the embedded text makes sense on its own."""
    headings = [
        chunk.metadata[key] for _, key in HEADERS_TO_SPLIT_ON if chunk.metadata.get(key)
    ]
    chunk.page_content = f"{' > '.join(headings)}\n{chunk.page_content}"


def load_chunks() -> list[Document]:
    all_chunks: list[Document] = []

    for access in ACCESS_LEVELS:
        paths = sorted((DOCS_DIR / access).glob("*.md"))
        if not paths:
            raise FileNotFoundError(f"No markdown docs found in {DOCS_DIR / access}")

        for path in paths:
            text = path.read_text(encoding="utf-8")
            chunks = markdown_splitter.split_text(text)

            for chunk in chunks:
                add_heading_context(chunk)

                # Milvus builds its schema from the first chunk's keys, so every chunk needs the same ones
                for _, key in HEADERS_TO_SPLIT_ON:
                    chunk.metadata.setdefault(key, "")

                chunk.metadata["source"] = path.relative_to(DOCS_DIR).as_posix()
                chunk.metadata["access"] = access

            all_chunks.extend(chunks)

    return all_chunks


def ingest() -> int:
    """Rebuild the vector store from the docs. Returns the number of chunks stored."""
    # Load first: if this fails, the existing collection is untouched
    chunks = load_chunks()
    vector_store = get_vector_store(drop_old=True)
    vector_store.add_documents(chunks)
    return len(chunks)


def main() -> None:
    load_dotenv()
    count = ingest()
    print(f"Stored {count} chunks.")


if __name__ == "__main__":
    main()
