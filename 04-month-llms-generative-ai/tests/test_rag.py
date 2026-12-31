from pathlib import Path
import numpy as np
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "mini-project" / "rag_document_qa"))
from rag_app.documents import load_markdown_documents
from rag_app.index import build_index
from rag_app.generator import ExtractiveAnswerer
from rag_app.pipeline import RAGPipeline
from rag_app.evaluation import load_questions, evaluate_retrieval


class KeywordEmbedder:
    """Deterministic toy embedding for integration test; one-hot dimensions for terms."""
    def __init__(self):
        self.vocab = {"audit": 0, "logs": 1, "retained": 2, "invoice": 3, "refund": 4,
                      "support": 5, "response": 6, "export": 7, "sso": 8, "security": 9}
    def encode(self, texts):
        result = np.zeros((len(texts), len(self.vocab)), dtype=np.float32)
        for i, text in enumerate(texts):
            for token, index in self.vocab.items():
                if token in text.lower():
                    result[i, index] = 1.0
            norm = np.linalg.norm(result[i])
            if norm:
                result[i] /= norm
        return result


def test_rag_returns_sources_and_can_abstain():
    kb = ROOT / "mini-project" / "rag_document_qa" / "knowledge_base"
    docs = load_markdown_documents(kb)
    embedder = KeywordEmbedder()
    store, _ = build_index(docs, embedder, chunk_size=700, overlap=80)
    rag = RAGPipeline(embedder, store, ExtractiveAnswerer(), top_k=3, min_similarity=0.0)
    result = rag.ask("How long are audit logs retained?")
    assert result["retrieved_chunks"] > 0
    assert result["sources"]
    assert "security_and_audit.md" in result["answer"]

    # Force evidence rejection; do not generate a fabricated answer.
    strict = RAGPipeline(embedder, store, ExtractiveAnswerer(), top_k=3, min_similarity=1.1)
    empty = strict.ask("What is the color of the moon?")
    assert "could not find sufficient evidence" in empty["answer"]


def test_retrieval_evaluation_metrics_shape():
    kb = ROOT / "mini-project" / "rag_document_qa" / "knowledge_base"
    docs = load_markdown_documents(kb)
    embedder = KeywordEmbedder()
    store, _ = build_index(docs, embedder)
    rag = RAGPipeline(embedder, store, ExtractiveAnswerer(), top_k=4, min_similarity=0.0)
    questions = load_questions(ROOT / "mini-project" / "rag_document_qa" / "data" / "golden_questions.jsonl")
    report = evaluate_retrieval(rag, questions, k=4)
    assert report["metrics"]["queries"] == len(questions)
    assert 0 <= report["metrics"]["hit_rate_at_k"] <= 1


def test_hashing_rag_abstains_for_unrepresented_query():
    from embeddings import HashingEmbedder
    kb = ROOT / "mini-project" / "rag_document_qa" / "knowledge_base"
    docs = load_markdown_documents(kb)
    embedder = HashingEmbedder()
    store, _ = build_index(docs, embedder)
    rag = RAGPipeline(embedder, store, ExtractiveAnswerer(), top_k=4, min_similarity=0.15)
    result = rag.ask("What is the color of the moon?")
    assert result["retrieved_chunks"] == 0
    assert "could not find sufficient evidence" in result["answer"]
