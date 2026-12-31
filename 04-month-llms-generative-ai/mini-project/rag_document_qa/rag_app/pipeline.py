from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
VECTOR_MODULE = ROOT / "04-vector-databases-rag"
if str(VECTOR_MODULE) not in sys.path:
    sys.path.insert(0, str(VECTOR_MODULE))
from prompt_templates import build_rag_prompt


class RAGPipeline:
    def __init__(self, embedder, vector_store, answerer, top_k: int = 4, min_similarity: float = 0.15):
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        self.embedder = embedder
        self.vector_store = vector_store
        self.answerer = answerer
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(self, question: str) -> list[dict]:
        vector = self.embedder.encode([question])[0]
        # Unknown/out-of-vocabulary queries can map to a zero vector in simple
        # offline embedders; abstain instead of attempting undefined cosine search.
        if float((vector ** 2).sum()) <= 1e-12:
            return []
        results = self.vector_store.search(vector, top_k=self.top_k)
        return [item for item in results if item["score"] >= self.min_similarity]

    def ask(self, question: str) -> dict:
        if not question or not question.strip():
            raise ValueError("question must not be empty")
        passages = self.retrieve(question)
        if not passages:
            answer = "I could not find sufficient evidence in the available documents."
        else:
            answer = self.answerer.generate(question, passages)
        sources = [{"id": p["id"], "source_id": p["metadata"].get("source_id", p["id"]),
                    "score": round(float(p["score"]), 4)} for p in passages]
        return {"question": question, "answer": answer, "sources": sources,
                "retrieved_chunks": len(passages)}
