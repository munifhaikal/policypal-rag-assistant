"""The Chroma vector store, with one collection per uploaded document.

Collection names include the user id, so files with the same name from different users stay separate.
"""

import hashlib
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import chromadb
from dotenv import load_dotenv
from langchain_chroma import Chroma

from rag.llm import get_embedding_model

load_dotenv(override=True)


def get_vector_dir() -> Path:
    path = Path(os.environ.get("VECTOR_DIR", "./vector_store")).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path


@lru_cache(maxsize=1)
def get_chroma_client() -> chromadb.PersistentClient:
    """Create and reuse one persistent Chroma client."""
    return chromadb.PersistentClient(path=str(get_vector_dir()))


def collection_name(user_id: int, name: str) -> str:
    """Create a valid per-user Chroma collection name (3-512 chars, alphanumeric start & end).

    Includes user_id and a short hash of the full filename so two users uploading
    files with the same name (e.g. Handbook.pdf) never share a collection.
    """
    digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
    raw_stem = re.sub(r"[^a-zA-Z0-9._-]+", "_", Path(name).stem)
    raw_stem = re.sub(r"\.{2,}", ".", raw_stem).strip("._-")

    prefix = f"u{user_id}_"
    suffix = f"_{digest}"
    max_stem = 512 - len(prefix) - len(suffix)
    stem = raw_stem[:max_stem].strip("._-") or "doc"
    return f"{prefix}{stem}{suffix}"


def get_store(collection: str) -> Chroma:
    """Open or create a Chroma collection using the shared client and embedding model."""
    return Chroma(
        client=get_chroma_client(),
        collection_name=collection,
        embedding_function=get_embedding_model(),
        collection_metadata={"hnsw:space": "cosine"},
    )


def list_collections() -> List[str]:
    vector_dir = get_vector_dir()
    if not vector_dir.exists():
        return []
    return sorted(c.name for c in get_chroma_client().list_collections())


def delete_collection(collection: str) -> None:
    """Delete a Chroma collection if it exists."""
    try:
        get_chroma_client().delete_collection(name=collection)
    except Exception:
        pass


def indexed_files(store: Chroma) -> Dict[str, int]:
    """Return a mapping of source filename -> chunk count in the collection."""
    counts: Dict[str, int] = {}
    metadatas = store.get(include=["metadatas"]).get("metadatas") or []
    for meta in metadatas:
        if meta and "source" in meta:
            src = str(meta["source"])
            counts[src] = counts.get(src, 0) + 1
    return counts
