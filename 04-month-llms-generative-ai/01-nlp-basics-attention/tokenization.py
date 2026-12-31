"""Small vocabulary tokenizer for learning token IDs, padding and special tokens."""
from __future__ import annotations

from collections import Counter
import re
from typing import Iterable


class VocabularyTokenizer:
    SPECIAL_TOKENS = ("[PAD]", "[UNK]", "[BOS]", "[EOS]")

    def __init__(self, lowercase: bool = True):
        self.lowercase = lowercase
        self.token_to_id: dict[str, int] = {}
        self.id_to_token: list[str] = []

    def _split(self, text: str) -> list[str]:
        if self.lowercase:
            text = text.lower()
        return re.findall(r"[\w]+|[^\w\s]", text, flags=re.UNICODE)

    def fit(self, texts: Iterable[str], min_freq: int = 1, max_vocab_size: int | None = None):
        if min_freq < 1:
            raise ValueError("min_freq must be >= 1")
        counts = Counter(token for text in texts for token in self._split(text))
        ordered = [t for t, c in counts.most_common() if c >= min_freq and t not in self.SPECIAL_TOKENS]
        if max_vocab_size is not None:
            ordered = ordered[: max(0, max_vocab_size - len(self.SPECIAL_TOKENS))]
        self.id_to_token = list(self.SPECIAL_TOKENS) + ordered
        self.token_to_id = {token: idx for idx, token in enumerate(self.id_to_token)}
        return self

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> list[int]:
        if not self.token_to_id:
            raise RuntimeError("Call fit() before encode().")
        ids = [self.token_to_id.get(token, self.token_to_id["[UNK]"]) for token in self._split(text)]
        if add_bos:
            ids.insert(0, self.token_to_id["[BOS]"])
        if add_eos:
            ids.append(self.token_to_id["[EOS]"])
        return ids

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        tokens = []
        for idx in ids:
            if idx < 0 or idx >= len(self.id_to_token):
                token = "[UNK]"
            else:
                token = self.id_to_token[int(idx)]
            if skip_special_tokens and token in self.SPECIAL_TOKENS:
                continue
            tokens.append(token)
        text = " ".join(tokens)
        return re.sub(r"\s+([.,!?;:])", r"\1", text)

    def pad(self, batch: list[list[int]], max_length: int | None = None) -> tuple[list[list[int]], list[list[int]]]:
        if not batch:
            return [], []
        target = max_length if max_length is not None else max(map(len, batch))
        if target < 0:
            raise ValueError("max_length must be non-negative")
        pad_id = self.token_to_id["[PAD]"]
        padded, masks = [], []
        for row in batch:
            clipped = row[:target]
            valid = len(clipped)
            padded.append(clipped + [pad_id] * (target - valid))
            masks.append([1] * valid + [0] * (target - valid))
        return padded, masks

    @property
    def vocab_size(self) -> int:
        return len(self.id_to_token)

    def save(self, path: str) -> None:
        import json
        from pathlib import Path
        Path(path).write_text(json.dumps({"lowercase": self.lowercase, "tokens": self.id_to_token}, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "VocabularyTokenizer":
        import json
        from pathlib import Path
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(lowercase=payload["lowercase"])
        obj.id_to_token = payload["tokens"]
        obj.token_to_id = {token: idx for idx, token in enumerate(obj.id_to_token)}
        return obj


if __name__ == "__main__":
    corpus = ["Transformers map tokens to contextual representations.", "Attention mixes information across tokens."]
    tokenizer = VocabularyTokenizer().fit(corpus)
    ids = tokenizer.encode("Attention helps language models.", add_bos=True, add_eos=True)
    print("vocab:", tokenizer.vocab_size)
    print("ids:", ids)
    print("decoded:", tokenizer.decode(ids))
