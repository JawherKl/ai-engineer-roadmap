"""Ranking metrics for RAG retrieval evaluation."""
from __future__ import annotations


def retrieval_metrics(retrieved_ids: list[list[str]], relevant_ids: list[set[str]], k: int = 5) -> dict:
    if len(retrieved_ids) != len(relevant_ids):
        raise ValueError("retrieved_ids and relevant_ids must have same number of queries")
    if k < 1:
        raise ValueError("k must be >= 1")
    if not retrieved_ids:
        return {"queries": 0, "hit_rate_at_k": 0.0, "recall_at_k": 0.0, "mrr": 0.0, "k": k}
    hits, recalls, reciprocal_ranks = [], [], []
    for retrieved, relevant in zip(retrieved_ids, relevant_ids):
        top = retrieved[:k]
        found = [identifier for identifier in top if identifier in relevant]
        hits.append(1.0 if found else 0.0)
        recalls.append(len(set(found)) / max(len(relevant), 1))
        rank = next((i + 1 for i, identifier in enumerate(top) if identifier in relevant), None)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
    return {"queries": len(retrieved_ids), "hit_rate_at_k": round(sum(hits) / len(hits), 4),
            "recall_at_k": round(sum(recalls) / len(recalls), 4),
            "mrr": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 4), "k": k}
