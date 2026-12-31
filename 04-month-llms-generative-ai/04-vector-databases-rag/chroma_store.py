"""Optional Chroma adapter. Install chromadb separately; no network required for local mode."""
from __future__ import annotations

class ChromaStore:
    def __init__(self, collection_name: str = "month4_knowledge", persist_path: str = "./chroma_db"):
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError("Install chromadb to use ChromaStore") from exc
        client = chromadb.PersistentClient(path=persist_path)
        self.collection = client.get_or_create_collection(name=collection_name, metadata={"hnsw:space": "cosine"})

    def add(self, ids, documents, embeddings, metadatas=None):
        if not ids:
            return
        self.collection.upsert(ids=ids, documents=documents, embeddings=embeddings.tolist(),
                               metadatas=metadatas or [{} for _ in ids])

    def search(self, query_embedding, top_k=5, where=None):
        result = self.collection.query(query_embeddings=[query_embedding.tolist()], n_results=top_k,
                                       where=where or None, include=["documents", "metadatas", "distances"])
        rows = []
        for i, identifier in enumerate(result["ids"][0]):
            rows.append({"id": identifier, "document": result["documents"][0][i],
                         "metadata": result["metadatas"][0][i],
                         "score": 1.0 - float(result["distances"][0][i])})
        return rows
