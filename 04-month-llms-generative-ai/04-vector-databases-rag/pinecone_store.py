"""Optional Pinecone managed vector DB adapter. Requires PINECONE_API_KEY and a provisioned index."""
from __future__ import annotations
import os

class PineconeStore:
    def __init__(self, index_name: str, namespace: str = "month4"):
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("Set PINECONE_API_KEY in the environment; never hard-code it")
        try:
            from pinecone import Pinecone
        except ImportError as exc:
            raise ImportError("Install pinecone") from exc
        self.client = Pinecone(api_key=api_key)
        self.index = self.client.Index(index_name)
        self.namespace = namespace

    def add(self, ids, vectors, documents, metadatas=None):
        metadatas = metadatas or [{} for _ in ids]
        payload = []
        for identifier, vector, document, metadata in zip(ids, vectors, documents, metadatas):
            payload.append({"id": identifier, "values": vector.tolist(),
                            "metadata": {**metadata, "text": document}})
        if payload:
            self.index.upsert(vectors=payload, namespace=self.namespace)

    def search(self, query_vector, top_k=5, where=None):
        result = self.index.query(vector=query_vector.tolist(), top_k=top_k, namespace=self.namespace,
                                  filter=where, include_metadata=True)
        rows = []
        for match in result.matches:
            meta = dict(match.metadata or {})
            document = meta.pop("text", "")
            rows.append({"id": match.id, "document": document, "metadata": meta,
                         "score": float(match.score)})
        return rows
