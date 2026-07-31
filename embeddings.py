
from typing import List

import requests

from config import JINA_API_KEY, JINA_MODEL, EMBEDDING_DIMENSIONS
from errors import ServiceError, classify_requests_exception

JINA_EMBEDDINGS_URL = "https://api.jina.ai/v1/embeddings"


def _embed(texts: List[str], task: str, dimensions: int = EMBEDDING_DIMENSIONS) -> List[List[float]]:
    if not JINA_API_KEY:
        raise ServiceError("Jina AI", "No API key configured. Add JINA_API_KEY to your secrets or .env file.")

    headers = {
        "Authorization": f"Bearer {JINA_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": JINA_MODEL,
        "task": task,
        "dimensions": dimensions,
        "input": texts,
    }

    try:
        response = requests.post(JINA_EMBEDDINGS_URL, headers=headers, json=payload, timeout=60)
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.RequestException as e:
        raise classify_requests_exception("Jina AI", e) from e
    except ValueError as e:  # response.json() failed to parse
        raise ServiceError("Jina AI", "Received an unreadable response from Jina AI.", e) from e

    try:
        items = sorted(data["data"], key=lambda item: item["index"])
        return [item["embedding"] for item in items]
    except (KeyError, TypeError) as e:
        raise ServiceError("Jina AI", "Received an unexpected response format from Jina AI.", e) from e


def embed_documents(texts: List[str], dimensions: int = EMBEDDING_DIMENSIONS) -> List[List[float]]:
    """Embed document chunks for storage (asymmetric 'passage' task)."""
    return _embed(texts, task="retrieval.passage", dimensions=dimensions)


def embed_query(text: str, dimensions: int = EMBEDDING_DIMENSIONS) -> List[float]:
    """Embed a user query (asymmetric 'query' task)."""
    return _embed([text], task="retrieval.query", dimensions=dimensions)[0]
