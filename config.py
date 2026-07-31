import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env before anything below reads os.environ. This must happen here,
# not in app.py, because app.py's imports (ingestion, vector_store, etc.)
# import this module first - if dotenv loaded later in app.py, every
# os.environ lookup below would already have run against an empty
# environment.
load_dotenv(dotenv_path=Path(__file__).parent / ".env")


def _get(key: str, default: str = "") -> str:
    """
    Read a setting from Streamlit secrets first, falling back to
    environment variables. Streamlit raises (rather than behaving like an
    empty dict) when no secrets.toml exists at all, so that case is caught
    explicitly instead of relying on a bare try/except at import time.
    """
    try:
        import streamlit as st

        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key, default)


# --- API keys -----------------------------------------------------------
PINECONE_API_KEY = _get("PINECONE_API_KEY")
JINA_API_KEY = _get("JINA_API_KEY")
GROQ_API_KEY = _get("GROQ_API_KEY")
GEMINI_API_KEY = _get("GEMINI_API_KEY")

# --- Pinecone -------------------------------------------------------------
PINECONE_INDEX_NAME = _get("PINECONE_INDEX_NAME", "rag-knowledge-base")
PINECONE_CLOUD = _get("PINECONE_CLOUD", "aws")
PINECONE_REGION = _get("PINECONE_REGION", "us-east-1")

# --- Embeddings (Jina AI) -------------------------------------------------
JINA_MODEL = _get("JINA_MODEL", "jina-embeddings-v3")
# Matryoshka truncation dimension. Jina v3 supports 32-1024.
# Exposed as a setting so the "compare dimensions" experiment is a one-line change.
EMBEDDING_DIMENSIONS = int(_get("EMBEDDING_DIMENSIONS", "1024"))

# --- Generation LLM (Groq) -------------------------------------------------
GROQ_MODEL = _get("GROQ_MODEL", "llama-3.3-70b-versatile")

# --- Judge LLM (Gemini) ----------------------------------------------------
GEMINI_MODEL = _get("GEMINI_MODEL", "gemini-2.5-flash-lite")

# --- Chunking ---------------------------------------------------------------
# Word-based chunking with a small overlap (~10%) as requested.
CHUNK_SIZE_WORDS = int(_get("CHUNK_SIZE_WORDS", "300"))
CHUNK_OVERLAP_WORDS = int(_get("CHUNK_OVERLAP_WORDS", "30"))

# --- Retrieval ---------------------------------------------------------------
TOP_K = int(_get("TOP_K", "4"))
