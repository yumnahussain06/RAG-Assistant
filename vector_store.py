from typing import Dict, List

from pinecone import Pinecone, ServerlessSpec
from pinecone import exceptions as pc_exceptions

from config import (
    PINECONE_API_KEY,
    PINECONE_INDEX_NAME,
    PINECONE_CLOUD,
    PINECONE_REGION,
    EMBEDDING_DIMENSIONS,
    TOP_K,
)
from errors import ServiceError, classify_pinecone_exception

_pc = None
_index = None


def _client() -> Pinecone:
    global _pc
    if _pc is None:
        if not PINECONE_API_KEY:
            raise ServiceError("Pinecone", "No API key configured. Add PINECONE_API_KEY to your secrets or .env file.")
        try:
            _pc = Pinecone(api_key=PINECONE_API_KEY)
        except pc_exceptions.PineconeException as e:
            raise classify_pinecone_exception(e) from e
        except (ConnectionError, TimeoutError) as e:
            raise classify_pinecone_exception(e) from e
    return _pc


def get_index():
    """Return the Pinecone index handle, creating the index if needed."""
    global _index
    if _index is not None:
        return _index

    pc = _client()
    try:
        existing = {idx["name"] for idx in pc.list_indexes()}

        if PINECONE_INDEX_NAME not in existing:
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=EMBEDDING_DIMENSIONS,
                metric="cosine",
                spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
            )

        _index = pc.Index(PINECONE_INDEX_NAME)
    except pc_exceptions.PineconeException as e:
        raise classify_pinecone_exception(e) from e
    except (ConnectionError, TimeoutError) as e:
        raise classify_pinecone_exception(e) from e

    return _index


def _namespace_for(filename: str) -> str:
    """
    Pinecone namespaces accept arbitrary non-empty strings, so the filename
    is used directly as the namespace. This keeps namespace <-> filename a
    1:1, reversible mapping with no separate lookup table needed.
    """
    return filename


def upsert_document(filename: str, chunks: List[str], embeddings: List[List[float]]) -> None:
    """Replace a document's vectors: clear its namespace, then upsert fresh chunks."""
    index = get_index()
    namespace = _namespace_for(filename)

    delete_document(filename)  # ensure no stale chunks from a previous version

    vectors = [
        {
            "id": f"{namespace}::chunk-{i}",
            "values": emb,
            "metadata": {"filename": filename, "chunk_index": i, "text": chunk},
        }
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]

    # Pinecone recommends batches of ~100 vectors per upsert call.
    batch_size = 100
    try:
        for i in range(0, len(vectors), batch_size):
            index.upsert(vectors=vectors[i : i + batch_size], namespace=namespace)
    except pc_exceptions.PineconeException as e:
        raise classify_pinecone_exception(e) from e
    except (ConnectionError, TimeoutError) as e:
        raise classify_pinecone_exception(e) from e


def delete_document(filename: str) -> None:
    """Delete all vectors belonging to a document (its whole namespace)."""
    index = get_index()
    namespace = _namespace_for(filename)
    try:
        index.delete(delete_all=True, namespace=namespace)
    except pc_exceptions.NotFoundException:
        # Namespace doesn't exist yet (e.g. first upload of this file) - fine.
        pass
    except pc_exceptions.PineconeApiException as e:
        # Pinecone also returns a generic 404-style error for an empty/
        # nonexistent namespace on some plans - treat 404 as harmless too.
        if getattr(e, "status", None) == 404:
            pass
        else:
            raise classify_pinecone_exception(e) from e
    except pc_exceptions.PineconeException as e:
        raise classify_pinecone_exception(e) from e
    except (ConnectionError, TimeoutError) as e:
        raise classify_pinecone_exception(e) from e


def list_active_documents() -> Dict[str, int]:
    """Return {filename: chunk_count} for every document currently indexed."""
    index = get_index()
    try:
        stats = index.describe_index_stats()
    except pc_exceptions.PineconeException as e:
        raise classify_pinecone_exception(e) from e
    except (ConnectionError, TimeoutError) as e:
        raise classify_pinecone_exception(e) from e

    namespaces = stats.get("namespaces", {}) or {}

    # Namespace name IS the filename (see _namespace_for), so the namespace
    # keys returned by Pinecone's stats are exactly the active document list.
    result = {}
    for ns, info in namespaces.items():
        if ns == "":
            continue
        result[ns] = info.get("vector_count", 0)
    return result


def query(query_embedding: List[float], top_k: int = TOP_K) -> List[dict]:
    """
    Search across every active document namespace and return the globally
    top-k most similar chunks.
    """
    index = get_index()
    namespaces = list(list_active_documents().keys())

    all_matches = []
    try:
        for ns in namespaces:
            response = index.query(
                vector=query_embedding,
                top_k=top_k,
                namespace=ns,
                include_metadata=True,
            )
            all_matches.extend(response.get("matches", []))
    except pc_exceptions.PineconeException as e:
        raise classify_pinecone_exception(e) from e
    except (ConnectionError, TimeoutError) as e:
        raise classify_pinecone_exception(e) from e

    all_matches.sort(key=lambda m: m["score"], reverse=True)
    return all_matches[:top_k]
