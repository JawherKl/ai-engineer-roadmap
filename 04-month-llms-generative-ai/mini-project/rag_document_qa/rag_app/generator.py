from __future__ import annotations
from collections import Counter
import re


class ExtractiveAnswerer:
    """Offline fallback: return high-overlap evidence sentences with their source IDs."""
    def generate(self, question: str, passages: list[dict]) -> str:
        if not passages:
            return "I could not find sufficient evidence in the available documents."
        query_terms = set(re.findall(r"[a-z0-9]+", question.lower()))
        candidates = []
        for passage in passages:
            source = passage["metadata"].get("source_id", passage["id"])
            sentences = re.split(r"(?<=[.!?])\s+", passage["document"].replace("\n", " "))
            for sentence in sentences:
                terms = set(re.findall(r"[a-z0-9]+", sentence.lower()))
                overlap = len(query_terms & terms) / max(len(query_terms), 1)
                if sentence.strip() and overlap > 0:
                    candidates.append((overlap + passage.get("score", 0.0) * 0.05, sentence.strip(), source))
        if not candidates:
            top = passages[0]
            return f"Relevant source excerpt: {top['document'][:400].strip()} [{top['metadata'].get('source_id', top['id'])}]"
        candidates.sort(reverse=True)
        unique = []
        seen = set()
        for _, sentence, source in candidates:
            if sentence not in seen:
                unique.append(f"{sentence} [{source}]")
                seen.add(sentence)
            if len(unique) == 3:
                break
        return " ".join(unique)


class FlanT5Answerer:
    def __init__(self, model_name: str = "google/flan-t5-small", max_new_tokens: int = 160):
        try:
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError("Install transformers to use the Flan-T5 generator") from exc
        self.generator = pipeline("text2text-generation", model=model_name)
        self.max_new_tokens = max_new_tokens

    def generate(self, question: str, passages: list[dict]) -> str:
        if not passages:
            return "I could not find sufficient evidence in the available documents."
        from prompt_templates import build_rag_prompt
        prompt = build_rag_prompt(question, passages)
        result = self.generator(prompt, max_new_tokens=self.max_new_tokens, do_sample=False)
        answer = result[0]["generated_text"].strip()
        # Add the retrieved source set as provenance. A human must still check support.
        sources = sorted({p["metadata"].get("source_id", p["id"]) for p in passages})
        return f"{answer}\n\nRetrieved sources: " + ", ".join(f"[{s}]" for s in sources)
