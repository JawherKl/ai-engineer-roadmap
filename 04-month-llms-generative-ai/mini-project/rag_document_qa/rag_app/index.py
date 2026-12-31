from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
VECTOR_MODULE = ROOT / "04-vector-databases-rag"
if str(VECTOR_MODULE) not in sys.path:
    sys.path.insert(0, str(VECTOR_MODULE))
from chunking import chunk_documents
from embeddings import HashingEmbedder, SentenceTransformerEmbedder
from vector_store import NumpyVectorStore


def make_embedder(kind: str = "hashing", model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    raise ValueError(f"Unsupported embedder: {kind}")


def build_index(documents: list[dict], embedder, chunk_size: int = 650, overlap: int = 100) -> tuple[NumpyVectorStore, list[dict]]:
    chunks = chunk_documents(documents, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        raise ValueError("No text chunks were produced")
    vectors = embedder.encode([chunk["text"] for chunk in chunks])
    store = NumpyVectorStore()
    store.add([c["id"] for c in chunks], vectors, [c["text"] for c in chunks], [c["metadata"] for c in chunks])
    return store, chunks


def load_index(path: str | Path) -> NumpyVectorStore:
    return NumpyVectorStore.load(path)
