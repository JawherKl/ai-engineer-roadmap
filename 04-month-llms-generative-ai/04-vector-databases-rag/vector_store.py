"""Exact cosine vector search and optional FAISS adapter."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np


class NumpyVectorStore:
    def __init__(self):
        self.vectors = np.empty((0, 0), dtype=np.float32)
        self.records: list[dict] = []

    def add(self, ids: list[str], vectors: np.ndarray, documents: list[str], metadatas: list[dict] | None = None):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(ids) != len(vectors) or len(documents) != len(ids):
            raise ValueError("ids, vectors and documents must have matching lengths; vectors must be 2-D")
        if not ids:
            return
        if len(set(ids)) != len(ids) or set(ids).intersection(r["id"] for r in self.records):
            raise ValueError("IDs must be unique")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        normalized = vectors / np.maximum(norms, 1e-12)
        if self.vectors.size and self.vectors.shape[1] != normalized.shape[1]:
            raise ValueError("embedding dimension mismatch")
        self.vectors = normalized if not self.records else np.vstack([self.vectors, normalized])
        metadatas = metadatas or [{} for _ in ids]
        if len(metadatas) != len(ids):
            raise ValueError("metadatas length must match ids")
        self.records.extend({"id": i, "document": d, "metadata": m} for i, d, m in zip(ids, documents, metadatas))

    def search(self, query_vector: np.ndarray, top_k: int = 5, where: dict | None = None) -> list[dict]:
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not self.records:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] != self.vectors.shape[1]:
            raise ValueError("query dimension mismatch")
        qnorm = np.linalg.norm(query)
        if qnorm == 0:
            raise ValueError("query vector must be non-zero")
        scores = (self.vectors @ (query / qnorm).T).ravel()
        candidates = []
        for index, score in enumerate(scores):
            record = self.records[index]
            if where and any(record["metadata"].get(k) != v for k, v in where.items()):
                continue
            candidates.append((index, float(score)))
        candidates.sort(key=lambda item: item[1], reverse=True)
        return [{**self.records[i], "score": score} for i, score in candidates[:top_k]]

    def save(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), vectors=self.vectors)
        path.with_suffix(".json").write_text(json.dumps(self.records, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "NumpyVectorStore":
        path = Path(path)
        obj = cls()
        obj.vectors = np.load(path.with_suffix(".npz"))["vectors"].astype(np.float32)
        obj.records = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if len(obj.records) != len(obj.vectors):
            raise ValueError("stored metadata/vector count mismatch")
        return obj


class FaissVectorStore:
    """Minimal FAISS IndexFlatIP adapter; input vectors are L2-normalized."""
    def __init__(self):
        try:
            import faiss
        except ImportError as exc:
            raise ImportError("Install faiss-cpu to use FaissVectorStore") from exc
        self.faiss = faiss
        self.index = None
        self.records: list[dict] = []

    def add(self, ids: list[str], vectors: np.ndarray, documents: list[str], metadatas: list[dict] | None = None):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(ids) != len(vectors) or len(documents) != len(ids):
            raise ValueError("input lengths mismatch")
        if len(set(ids)) != len(ids) or set(ids).intersection(r["id"] for r in self.records):
            raise ValueError("IDs must be unique")
        if not len(ids):
            return
        self.faiss.normalize_L2(vectors)
        if self.index is None:
            self.index = self.faiss.IndexFlatIP(vectors.shape[1])
        elif self.index.d != vectors.shape[1]:
            raise ValueError("embedding dimension mismatch")
        self.index.add(vectors)
        metas = metadatas or [{} for _ in ids]
        self.records.extend({"id": i, "document": d, "metadata": m} for i, d, m in zip(ids, documents, metas))

    def search(self, query_vector: np.ndarray, top_k: int = 5):
        if self.index is None or not self.records:
            return []
        q = np.asarray(query_vector, dtype=np.float32).reshape(1, -1).copy()
        if q.shape[1] != self.index.d:
            raise ValueError("query dimension mismatch")
        self.faiss.normalize_L2(q)
        scores, indices = self.index.search(q, min(top_k, len(self.records)))
        return [{**self.records[i], "score": float(score)} for score, i in zip(scores[0], indices[0]) if i >= 0]
