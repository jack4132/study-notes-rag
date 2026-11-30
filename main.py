"""
main.py
-------
FastAPI backend wrapping our existing RAG logic (rag_chain.py) and
ingestion logic (ingest.py) so frontends (Web, Android) can call it
over HTTP.

Run:
    uvicorn main:app --reload --port 8000

Test:
    http://localhost:8000/docs   (interactive API docs)
"""

# Load .env into the process environment FIRST, before any other local
# imports - rag_chain.py/ingest.py/auth.py all read env vars (OPENAI_API_KEY,
# FIREBASE_SERVICE_ACCOUNT_PATH) at MODULE IMPORT time, not lazily, so this
# must run before those modules are imported below. This was a pre-existing
# gap (.env existed but nothing ever actually loaded it into os.environ -
# it happened to "work" before only if you'd separately exported the vars
# in your shell).
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, UploadFile, File, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from pathlib import Path
from typing import Optional
import shutil

from rag_chain import ask, ask_stream
from list_sources import list_sources
from ingest import ingest_single_file, ingest_single_file_advanced
from auth import get_current_user

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

app = FastAPI(title="Study Notes Assistant API")

# Allow frontend (React dev server, Android emulator) to call this API.
# In production, replace "*" with your actual frontend URL(s).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---- Request/response shapes (Pydantic models) ----
class ChatRequest(BaseModel):
    message: str
    source: Optional[str] = None  # optional filename to scope retrieval to


class ChatResponse(BaseModel):
    answer: str


# ---- Endpoints ----

@app.get("/")
def root():
    return {"status": "ok", "service": "Study Notes Assistant API"}


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest, uid: str = Depends(get_current_user)):
    """
    Takes a user question, runs it through the RAG chain (retrieval +
    citation-enforcing prompt + LLM), returns the answer. Scoped to the
    authenticated user's own documents only.
    Non-streaming version - full answer returned in one response.
    """
    answer = ask(request.message, owner_id=uid, source=request.source)
    return ChatResponse(answer=answer)


@app.post("/api/chat/stream")
async def chat_stream(request: ChatRequest, uid: str = Depends(get_current_user)):
    """
    Same as /api/chat but streams the answer token-by-token using
    Server-Sent Events (SSE), so the frontend can show a live "typing"
    effect instead of waiting for the full answer. Scoped to the
    authenticated user's own documents only.
    """
    async def event_generator():
        async for token in ask_stream(request.message, owner_id=uid, source=request.source):
            # SSE wire format: each message starts with "data: " and
            # ends with two newlines. We escape real newlines in the
            # token so one SSE message isn't accidentally split.
            safe_token = token.replace("\n", "\\n")
            yield f"data: {safe_token}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")


@app.get("/api/documents")
def list_documents(uid: str = Depends(get_current_user)):
    """
    Direct metadata query - lists every unique document currently in
    ChromaDB THAT BELONGS TO THE AUTHENTICATED USER, with chunk counts.
    NOT routed through the LLM/RAG chain, since "how many/which documents"
    is a database question, not a content question (see our earlier
    debugging notes on this).
    """
    sources = list_sources(uid)
    return {
        "total_chunks": sum(sources.values()),
        "documents": [
            {"filename": name, "chunk_count": count}
            for name, count in sources.items()
        ],
    }


@app.post("/api/upload")
async def upload_document(
    file: UploadFile = File(...),
    mode: str = Form("basic"),
    uid: str = Depends(get_current_user),
):
    """
    Accepts a PDF file upload, saves it to data/<uid>/, runs ingestion
    (split + embed + store in ChromaDB, tagged with the authenticated
    user's uid), returns how many chunks were created. This is what
    powers "upload a document" in the frontend.

    Files are namespaced per-user on disk (data/<uid>/filename) so two
    different users uploading a file with the same name never collide,
    and every stored chunk's metadata.owner_id is set to this uid so
    other users can never see or query it.

    mode:
      "basic"    - fast, free, reads the PDF's text layer (pypdf).
                   Works great for normal digitally-created PDFs.
      "advanced" - slower, small OpenAI cost per page, renders each
                   page as an image and reads it visually (gpt-4o
                   vision). Use for scanned PDFs or documents with
                   broken/garbled text layers (complex embedded fonts,
                   some Indic-script documents, etc).
    """
    if not file.filename.lower().endswith(".pdf"):
        return {"error": "Only PDF files are supported right now."}

    user_dir = DATA_DIR / uid
    user_dir.mkdir(parents=True, exist_ok=True)
    save_path = user_dir / file.filename
    with open(save_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    if mode == "advanced":
        chunk_count = ingest_single_file_advanced(str(save_path), owner_id=uid)
    else:
        chunk_count = ingest_single_file(str(save_path), owner_id=uid)

    return {
        "filename": file.filename,
        "chunks_created": chunk_count,
        "mode": mode,
        "status": "ingested",
    }
