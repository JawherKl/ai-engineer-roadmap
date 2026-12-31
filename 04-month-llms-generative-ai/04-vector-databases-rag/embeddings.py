"""Embedding adapters: deterministic local hashing or Hugging Face SentenceTransformers."""
from __future__ import annotations
import hashlib
import re
import numpy as np


class HashingEmbedder:
    """Offline deterministic feature hashing; fast but not semantic language embeddings."""
    STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "can", "do", "does",
                 "for", "from", "how", "i", "in", "is", "it", "of", "on", "or",
                 "the", "to", "was", "what", "when", "where", "who", "with"}
    def __init__(self, dimensions: int = 384):
        if dimensions <= 0:
            raise ValueError("dimensions must be > 0")
        self.dimensions = dimensions

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = [t for t in re.findall(r"[a-z0-9_]+", text.lower()) if t not in self.STOPWORDS]
            for token in tokens:
                digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
                number = int.from_bytes(digest, "little")
                index = number % self.dimensions
                sign = 1.0 if (number >> 8) & 1 else -1.0
                matrix[row, index] += sign
            norm = np.linalg.norm(matrix[row])
            if norm:
                matrix[row] /= norm
        return matrix


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError("Install sentence-transformers to use semantic embeddings") from exc
        self.model = SentenceTransformer(model_name, device=device)
        self.model_name = model_name

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, convert_to_numpy=True, normalize_embeddings=True,
                                    show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)
