from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter

from parking_chatbot.config import DOCS_DIR

ACCESS_LEVELS = ["public", "internal"]
HEADERS_TO_SPLIT_ON = [("#", "h1"), ("##", "h2")]

markdown_splitter = MarkdownHeaderTextSplitter(HEADERS_TO_SPLIT_ON)


def add_heading_context(chunk: Document) -> None:
    """Prepend the heading path so the embedded text makes sense on its own."""
    headings = [chunk.metadata[key] for _, key in HEADERS_TO_SPLIT_ON if key in chunk.metadata]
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
                chunk.metadata["source"] = path.relative_to(DOCS_DIR).as_posix()
                chunk.metadata["access"] = access

            all_chunks.extend(chunks)

    return all_chunks


if __name__ == "__main__":
    chunks = load_chunks()
    print(f"Total chunks: {len(chunks)}\n")

    for i, chunk in enumerate(chunks):
        print(f"--- chunk {i} ---")
        print(chunk.metadata)
        print(chunk.page_content)
        print()
