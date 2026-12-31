"""Evaluate source retrieval against the hand-authored gold questions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
PROJECT = HERE / "rag_document_qa"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from rag_app.config import INDEX_PATH, ARTIFACTS_DIR
from rag_app.index import make_embedder, load_index
from rag_app.generator import ExtractiveAnswerer
from rag_app.pipeline import RAGPipeline
from rag_app.evaluation import load_questions, evaluate_retrieval


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embedder", choices=["hashing", "sentence-transformers"], default="hashing")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()
    manifest_path = INDEX_PATH.with_suffix(".config.json")
    if not INDEX_PATH.with_suffix(".npz").exists() or not manifest_path.exists():
        raise SystemExit("Index missing. Run: python run_rag.py --rebuild")
    expected_manifest = {"embedder": args.embedder,
                         "embedding_model": args.embedding_model if args.embedder == "sentence-transformers" else None,
                         "normalization": "l2", "chunk_size": 650, "overlap": 100}
    actual_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if actual_manifest != expected_manifest:
        raise SystemExit("Embedding/index configuration mismatch. Use the same embedder/model as index creation, or rebuild.")
    embedder = make_embedder(args.embedder, args.embedding_model)
    store = load_index(INDEX_PATH)
    rag = RAGPipeline(embedder, store, ExtractiveAnswerer(), top_k=args.top_k)
    questions = load_questions(PROJECT / "data" / "golden_questions.jsonl")
    report = evaluate_retrieval(rag, questions, k=args.top_k)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out = ARTIFACTS_DIR / "retrieval_evaluation.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print("report:", out)

if __name__ == "__main__":
    main()
