"""Load documents from ./data, chunk them, embed with Gemini, store in pgvector.

Usage: python -m app.ingest
"""
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from app.config import get_vectorstore

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_chunks() -> list[Document]:
    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#", "h1"), ("##", "h2")], strip_headers=False
    )
    size_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)

    chunks: list[Document] = []
    for path in sorted(DATA_DIR.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for section in header_splitter.split_text(text):
            section.metadata["source"] = path.name
            chunks.extend(size_splitter.split_documents([section]))
    return chunks


def main() -> None:
    chunks = load_chunks()
    store = get_vectorstore()
    # Re-ingest cleanly each run so the demo is idempotent
    store.delete_collection()
    store.create_collection()
    store.add_documents(chunks)
    print(f"Ingested {len(chunks)} chunks from {DATA_DIR}")


if __name__ == "__main__":
    main()
