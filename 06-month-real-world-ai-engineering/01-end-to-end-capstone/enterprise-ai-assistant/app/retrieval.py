from __future__ import annotations
from pathlib import Path
import re, sys
from typing import Protocol

class Retriever(Protocol):
    name: str
    def retrieve(self, question: str, top_k: int = 4) -> list[dict]: ...

class LocalKeywordRetriever:
    """Transparent offline fallback over markdown; not a semantic vector retriever."""
    name = "local-keyword-fallback"
    def __init__(self, directory: Path):
        self.docs = []
        for path in sorted(directory.glob("*.md")):
            text = path.read_text(encoding="utf-8").strip()
            if text:
                self.docs.append({"source_id": path.name, "text": text})

    @staticmethod
    def _terms(value: str) -> set[str]:
        stop = {"the", "and", "for", "are", "was", "were", "what", "when", "where", "who", "how",
                "why", "can", "could", "would", "should", "with", "from", "that", "this", "there",
                "their", "your", "you", "our", "not", "but", "into", "about", "does", "did", "is",
                "has", "have", "had", "all", "any", "a", "an", "of", "to", "in", "on", "at", "by"}
        return {x for x in re.findall(r"[a-z0-9]+", value.lower()) if len(x) > 2 and x not in stop}

    def retrieve(self, question: str, top_k: int = 4) -> list[dict]:
        q = self._terms(question)
        ranked = []
        for doc in self.docs:
            terms = self._terms(doc["text"])
            overlap = len(q & terms)
            if overlap:
                ranked.append((overlap / max(len(q), 1), doc))
        ranked.sort(key=lambda x: x[0], reverse=True)
        out = []
        for score, doc in ranked:
            if score < 0.18:
                continue
            out.append({"id": doc["source_id"], "source_id": doc["source_id"],
                        "text": doc["text"], "score": float(score), "metadata": {"source_id": doc["source_id"]}})
            if len(out) >= top_k:
                break
        return out

class Month4RAGRetriever:
    """Thin adapter over Month 4's existing RAG package; no duplicate vector implementation."""
    name = "month4-rag"
    def __init__(self, month4_root: Path, knowledge_base: Path | None = None):
        self.month4_root = month4_root.resolve()
        self.project_root = self.month4_root / "mini-project" / "rag_document_qa"
        self.vector_root = self.month4_root / "04-vector-databases-rag"
        if not self.project_root.exists() or not self.vector_root.exists():
            raise FileNotFoundError(f"Month 4 RAG package not found under {self.month4_root}")
        # Month 4 uses top-level imports (chunking.py, embeddings.py, vector_store.py).
        for value in (str(self.project_root), str(self.vector_root)):
            if value not in sys.path:
                sys.path.insert(0, value)
        from rag_app.documents import load_markdown_documents
        from rag_app.index import build_index, make_embedder
        from rag_app.pipeline import RAGPipeline
        from rag_app.generator import ExtractiveAnswerer
        docs = load_markdown_documents(knowledge_base or (self.project_root / "knowledge_base"))
        self.embedder = make_embedder("hashing")
        store, self.chunks = build_index(docs, self.embedder)
        self.pipeline = RAGPipeline(self.embedder, store, ExtractiveAnswerer(), top_k=4, min_similarity=0.08)

    def retrieve(self, question: str, top_k: int = 4) -> list[dict]:
        matches = self.pipeline.retrieve(question)[:top_k]
        result = []
        for item in matches:
            meta = item.get("metadata", {})
            source = meta.get("source_id") or meta.get("source") or item["id"]
            result.append({"id": item["id"], "source_id": source,
                           "text": item.get("document", ""), "score": float(item.get("score", 0.0)),
                           "metadata": meta})
        return result

def build_retriever(repo_root: Path, month4_root: str | None, local_kb: Path) -> Retriever:
    candidate = Path(month4_root).expanduser() if month4_root else repo_root / "04-month-llms-generative-ai"
    try:
        return Month4RAGRetriever(candidate)
    except Exception:
        return LocalKeywordRetriever(local_kb)
