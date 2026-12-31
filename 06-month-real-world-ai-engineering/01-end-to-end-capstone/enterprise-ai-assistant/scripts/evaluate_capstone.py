from __future__ import annotations
import json, sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent.parent.parent
sys.path.insert(0, str(HERE))
from app.agent import EnterpriseAgent
from app.cache import TTLCache
from app.providers import FallbackAnswerer, ExtractiveAnswerer
from app.retrieval import build_retriever
from app.tools import Principal


def main():
    repo_root = ROOT
    # Locate Month 4 from conventional repo layout; local KB remains deterministic fallback.
    retriever = build_retriever(repo_root, os.getenv("MONTH4_ROOT") or None, HERE / "knowledge_base")
    agent = EnterpriseAgent(retriever, FallbackAnswerer(None, ExtractiveAnswerer()), cache=TTLCache(ttl_seconds=0))
    principal = Principal("eval-tenant", "customer-001", ("customer", "support"))
    cases = [json.loads(line) for line in (HERE / "data/golden_questions.jsonl").read_text().splitlines() if line.strip()]
    route_ok = citations = retrieval_hits = keyword_hits = 0
    details = []
    for case in cases:
        result = agent.chat(case["question"], principal)
        expected = case["route"] == result["route"]
        route_ok += int(expected)
        source_ids = {c["source_id"] for c in result["citations"]}
        hit = case["expected_source"] is None or case["expected_source"] in source_ids
        retrieval_hits += int(hit)
        citations += int(bool(result["citations"]) if case["route"] == "rag_answer" else True)
        text = result["answer"].lower()
        keyword = not case["keywords"] or any(k.lower() in text for k in case["keywords"])
        keyword_hits += int(keyword)
        details.append({"question": case["question"], "expected_route": case["route"],
                        "actual_route": result["route"], "route_match": expected,
                        "expected_source": case["expected_source"], "retrieved_sources": sorted(source_ids),
                        "source_hit": hit, "keyword_match": keyword})
    count = max(1, len(cases))
    report = {"case_count": len(cases), "retriever": retriever.name,
              "metrics": {"route_accuracy": round(route_ok/count, 4),
                          "expected_source_hit_rate": round(retrieval_hits/count, 4),
                          "citation_presence_rate": round(citations/count, 4),
                          "keyword_smoke_rate": round(keyword_hits/count, 4)},
              "details": details,
              "limitations": ["Tiny hand-authored smoke-test set, not statistically representative.",
                              "Keyword overlap and citation presence do not prove entailment or answer faithfulness.",
                              "No live LLM provider or Month 5 service is exercised."]}
    output = HERE / "outputs" / "capstone_evaluation.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
    print(f"Report written to {output}")

if __name__ == "__main__": main()
