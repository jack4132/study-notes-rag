"""
ingest.py
---------
Purpose: Read PDF study notes, break into chunks, convert chunks into
embeddings (vectors), store them in a local ChromaDB so we can later
search them semantically.

Exposes ingest_single_file() for use by FastAPI's /api/upload endpoint,
and can also be run standalone to bulk-ingest everything in data/:
    python ingest.py
"""

import re
import base64
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF - pure Python, no system binary needed (unlike pdftoppm)
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from openai_clients import EMBEDDING_MODEL, VISION_MODEL

# ---- Config ----
DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50


def remove_repeated_boilerplate(pages):
    """
    Auto-detect lines that repeat across most pages of THIS document
    (e.g. book title in footer, page numbers) and strip them out.
    Generic - works for any PDF, not hardcoded to one book's title.
    """
    if len(pages) < 3:
        return pages  # too few pages to reliably detect repetition

    line_counts = Counter()
    for page in pages:
        lines = {line.strip() for line in page.page_content.split("\n") if line.strip()}
        line_counts.update(lines)

    # A line appearing on >50% of pages is almost certainly boilerplate
    threshold = len(pages) * 0.5
    boilerplate_lines = {line for line, count in line_counts.items() if count > threshold}

    for page in pages:
        cleaned_lines = [
            line for line in page.page_content.split("\n")
            if line.strip() not in boilerplate_lines
        ]
        page.page_content = "\n".join(cleaned_lines)
        # Also strip standalone page-number-only lines
        page.page_content = re.sub(r"(?m)^\s*\d+\s*$", "", page.page_content).strip()

    return pages


def load_single_pdf(file_path: str, owner_id: str):
    """Load one PDF, clean boilerplate, tag metadata with filename + owner."""
    file_path = Path(file_path)
    loader = PyPDFLoader(str(file_path))
    docs = loader.load()  # one Document object per page

    for doc in docs:
        doc.metadata["source"] = file_path.name
        doc.metadata["owner_id"] = owner_id

    docs = remove_repeated_boilerplate(docs)
    return docs


def load_documents(owner_id: str = "cli-bulk-import"):
    """Load every PDF in data/ folder (bulk mode for standalone script).
    `owner_id` defaults to a fixed CLI tag since this path has no logged-in
    user - only used for manual/admin bulk ingestion via `python ingest.py`."""
    all_docs = []
    pdf_files = list(DATA_DIR.glob("*.pdf"))

    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in {DATA_DIR}/")

    for pdf_path in pdf_files:
        docs = load_single_pdf(str(pdf_path), owner_id)
        all_docs.extend(docs)
        print(f"Loaded {len(docs)} pages from {pdf_path.name}")

    return all_docs


def split_documents(docs):
    """Break page-level documents into smaller overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    # Drop near-empty chunks (leftover noise after cleaning, e.g. < 30 chars)
    chunks = [c for c in chunks if len(c.page_content.strip()) >= 30]

    print(f"Split into {len(chunks)} chunks "
          f"(chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP})")
    return chunks


def embed_and_store(chunks):
    """Generate embeddings for each chunk and persist in ChromaDB."""
    embeddings = OpenAIEmbeddings(model=EMBEDDING_MODEL)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    print(f"Stored {len(chunks)} chunks in ChromaDB at '{CHROMA_DIR}/'")
    return vectorstore


def ingest_single_file(file_path: str, owner_id: str) -> int:
    """
    Public function for API use: ingest ONE file (already saved to disk),
    returns number of chunks created. Used by /api/upload (mode=basic).
    Every chunk is tagged with `owner_id` so retrieval/listing can be
    scoped to just this user's documents.
    """
    docs = load_single_pdf(file_path, owner_id)
    chunks = split_documents(docs)
    embed_and_store(chunks)
    return len(chunks)


# ---- Advanced ingestion: vision-based OCR fallback ----
# For PDFs with broken/unreliable text layers (e.g. custom embedded fonts,
# scanned pages, complex scripts with incomplete Unicode mapping) - renders
# each page as an image and reads it visually via gpt-4o vision, instead of
# relying on the PDF's (possibly corrupted) internal text data.

def render_pdf_pages_to_images(file_path: str, dpi: int = 150):
    """Renders each page of a PDF to PNG image bytes using PyMuPDF."""
    doc = fitz.open(file_path)
    zoom = dpi / 72  # PyMuPDF's default is 72 dpi
    matrix = fitz.Matrix(zoom, zoom)
    images = []
    for page in doc:
        pix = page.get_pixmap(matrix=matrix)
        images.append(pix.tobytes("png"))
    doc.close()
    return images


def extract_text_from_image(image_bytes: bytes, llm_vision) -> str:
    """Sends one page image to gpt-4o vision, asks for a plain transcription."""
    b64 = base64.b64encode(image_bytes).decode("utf-8")
    message = HumanMessage(content=[
        {
            "type": "text",
            "text": (
                "Transcribe ALL visible text from this page exactly as "
                "written, preserving reading order and original language/"
                "script. Output ONLY the transcribed text, no commentary, "
                "no translation, no explanation."
            ),
        },
        {
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{b64}"},
        },
    ])
    response = llm_vision.invoke([message])
    return response.content


def load_single_pdf_advanced(file_path: str, owner_id: str):
    """
    Vision-OCR version of load_single_pdf(). Returns one Document per page,
    same shape as the basic loader, so it plugs into the same
    split_documents()/embed_and_store() pipeline downstream.
    """
    file_path = Path(file_path)
    images = render_pdf_pages_to_images(str(file_path))
    llm_vision = ChatOpenAI(model=VISION_MODEL, temperature=0)

    docs = []
    for i, image_bytes in enumerate(images):
        text = extract_text_from_image(image_bytes, llm_vision)
        docs.append(Document(
            page_content=text,
            metadata={"source": file_path.name, "page": i, "owner_id": owner_id},
        ))
        print(f"  OCR'd page {i + 1}/{len(images)} of {file_path.name}")

    return docs


def ingest_single_file_advanced(file_path: str, owner_id: str) -> int:
    """
    Public function for API use: ingest ONE file using vision-OCR instead
    of the PDF's text layer. Slower and has a small OpenAI cost per page,
    but works on documents where ingest_single_file() fails/garbles text.
    Used by /api/upload (mode=advanced). Tagged with `owner_id` same as
    the basic path.
    """
    docs = load_single_pdf_advanced(file_path, owner_id)
    chunks = split_documents(docs)
    embed_and_store(chunks)
    return len(chunks)


def main():
    docs = load_documents()
    chunks = split_documents(docs)
    embed_and_store(chunks)
    print("\nIngestion complete. You can now run rag_chain.py to query your notes.")


if __name__ == "__main__":
    main()
