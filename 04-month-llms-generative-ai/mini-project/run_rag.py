"""Build/query the Month 4 RAG help-center demo."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
HERE = Path(__file__).resolve().parent
PROJECT = HERE / "rag_document_qa"
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from rag_app.config import KNOWLEDGE_BASE_DIR, ARTIFACTS_DIR, INDEX_PATH
from rag_app.documents import load_markdown_documents
from rag_app.index import make_embedder, build_index, load_index
from rag_app.generator import ExtractiveAnswerer, FlanT5Answerer
from rag_app.pipeline import RAGPipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", default="How long are audit logs retained?")
    parser.add_argument("--rebuild", action="store_true", help="re-ingest and rebuild the local vector index")
    parser.add_argument("--embedder", choices=["hashing", "sentence-transformers"], default="hashing")
    parser.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--generator", choices=["extractive", "flan-t5"], default="extractive")
    parser.add_argument("--generation-model", default="google/flan-t5-small")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--min-similarity", type=float, default=0.15)
    args = parser.parse_args()
    embedder = make_embedder(args.embedder, args.embedding_model)
    manifest_path = INDEX_PATH.with_suffix(".config.json")
    expected_manifest = {"embedder": args.embedder,
                         "embedding_model": args.embedding_model if args.embedder == "sentence-transformers" else None,
                         "normalization": "l2", "chunk_size": 650, "overlap": 100}
    index_files_exist = (INDEX_PATH.with_suffix(".npz").exists()
                         and INDEX_PATH.with_suffix(".json").exists()
                         and manifest_path.exists())
    if args.rebuild or not index_files_exist:
        docs = load_markdown_documents(KNOWLEDGE_BASE_DIR)
        store, chunks = build_index(docs, embedder)
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        store.save(INDEX_PATH)
        manifest_path.write_text(json.dumps(expected_manifest, indent=2), encoding="utf-8")
        print(f"Indexed {len(docs)} documents into {len(chunks)} chunks.")
    else:
        actual_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if actual_manifest != expected_manifest:
            raise SystemExit("Embedding/index configuration mismatch. Rebuild with --rebuild and keep the same embedder/model for future queries.")
        store = load_index(INDEX_PATH)
    answerer = ExtractiveAnswerer() if args.generator == "extractive" else FlanT5Answerer(args.generation_model)
    rag = RAGPipeline(embedder, store, answerer, top_k=args.top_k, min_similarity=args.min_similarity)
    result = rag.ask(args.question)
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    main()
