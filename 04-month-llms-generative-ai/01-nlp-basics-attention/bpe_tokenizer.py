"""Tiny character-level BPE learner for educational experiments (not production use)."""
from __future__ import annotations
from collections import Counter


class CharacterBPE:
    def __init__(self, num_merges: int = 50):
        if num_merges < 0:
            raise ValueError("num_merges must be >= 0")
        self.num_merges = num_merges
        self.merges: list[tuple[str, str]] = []
        self.vocabulary: set[str] = set()

    @staticmethod
    def _word_symbols(word: str) -> tuple[str, ...]:
        return tuple(list(word) + ["</w>"])

    def fit(self, texts: list[str]) -> "CharacterBPE":
        words = Counter()
        for text in texts:
            for word in text.strip().split():
                words[self._word_symbols(word)] += 1
        for _ in range(self.num_merges):
            pair_counts: Counter[tuple[str, str]] = Counter()
            for symbols, frequency in words.items():
                for pair in zip(symbols, symbols[1:]):
                    pair_counts[pair] += frequency
            if not pair_counts:
                break
            best, count = pair_counts.most_common(1)[0]
            if count < 2:
                break
            self.merges.append(best)
            updated = Counter()
            for symbols, frequency in words.items():
                merged, i = [], 0
                while i < len(symbols):
                    if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best:
                        merged.append(symbols[i] + symbols[i + 1])
                        i += 2
                    else:
                        merged.append(symbols[i])
                        i += 1
                updated[tuple(merged)] += frequency
            words = updated
        self.vocabulary = {piece for word in words for piece in word}
        return self

    def encode_word(self, word: str) -> list[str]:
        symbols = list(self._word_symbols(word))
        for pair in self.merges:
            merged, i = [], 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == pair:
                    merged.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    merged.append(symbols[i])
                    i += 1
            symbols = merged
        return symbols

    def encode(self, text: str) -> list[list[str]]:
        return [self.encode_word(word) for word in text.strip().split()]


if __name__ == "__main__":
    bpe = CharacterBPE(num_merges=20).fit(["low lower lowest", "new newer newest"])
    print(bpe.encode("lower newest"))
