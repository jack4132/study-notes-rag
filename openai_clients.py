"""
openai_clients.py
------------------
Shared OpenAI client configuration.

Render (and some other cloud hosts) have broken/incomplete IPv6 outbound
networking. httpx (used internally by the OpenAI SDK) tries IPv6 first
by default, which hangs/fails on these hosts and surfaces as a generic
"APIConnectionError: Connection error" - even though the API key and
everything else is correct.

Fix: force IPv4-only connections via a custom httpx client, shared by
both embeddings and chat model instances.
"""

import os
from dotenv import load_dotenv

# Loaded here (not just in main.py) because rag_chain.py, ingest.py, and
# list_sources.py can all also be run standalone as CLI scripts
# (`python rag_chain.py`, etc.), not just imported by the FastAPI app -
# this is the common import both of them hit first, so it's the one
# reliable place to guarantee .env is loaded before OPENAI_API_KEY is read.
load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"
VISION_MODEL = "gpt-4o"  # needed for image/OCR reading - gpt-4o-mini has no vision support
