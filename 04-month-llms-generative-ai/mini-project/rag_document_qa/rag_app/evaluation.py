from __future__ import annotations
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[3]
IMPL = ROOT / "implementations"
if str(IMPL) not in sys.path:
    sys.path.insert(0, str(IMPL))
from rag_evaluation import retrieval_metrics


def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def evaluate_retrieval(rag_pipeline, questions: list[dict], k: int = 4) -> dict:
    retrieved_ids, relevant_ids = [], []
    detail = []
    for item in questions:
        matches = rag_pipeline.retrieve(item["question"])
        source_ids = [match["metadata"].get("source_id", match["id"]) for match in matches[:k]]
        retrieved_ids.append(source_ids)
        relevant = set(item["relevant_source_ids"])
        relevant_ids.append(relevant)
        detail.append({"question": item["question"], "retrieved_source_ids": source_ids,
                       "relevant_source_ids": sorted(relevant),
                       "hit": bool(set(source_ids) & relevant)})
    return {"metrics": retrieval_metrics(retrieved_ids, relevant_ids, k), "details": detail,
            "limitations": ["Small hand-authored smoke-test set; not statistically representative.",
                            "Measures source retrieval only, not answer faithfulness or helpfulness."]}
