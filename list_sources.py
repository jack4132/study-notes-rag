"""
list_sources.py
----------------
Shared vectorstore connection + a function to list every unique document
currently stored in ChromaDB. Can be run standalone (prints a report) or
imported by main.py (just uses the vectorstore/list_sources function).
"""

from dotenv import load_dotenv
from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma

load_dotenv()

CHROMA_DIR = "chroma_db"

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


def list_sources(owner_id: str):
    """Return {filename: chunk_count} for every document owned by `owner_id`."""
    all_data = vectorstore.get(where={"owner_id": owner_id})
    metadatas = all_data["metadatas"]

    sources = {}
    for meta in metadatas:
        source = meta.get("source", "unknown")
        sources[source] = sources.get(source, 0) + 1
    return sources


if __name__ == "__main__":
    import sys
    owner_id = sys.argv[1] if len(sys.argv) > 1 else "cli-bulk-import"
    sources = list_sources(owner_id)
    total_chunks = sum(sources.values())
    print(f"Owner: {owner_id}")
    print(f"Total chunks: {total_chunks}")
    print(f"Unique documents: {len(sources)}\n")
    for name, count in sorted(sources.items()):
        print(f"- {name}  ({count} chunks)")
