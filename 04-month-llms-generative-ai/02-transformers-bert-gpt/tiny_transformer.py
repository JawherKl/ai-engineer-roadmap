"""Small pre-norm Transformer teaching models: BERT-like encoder and GPT-like decoder."""
from __future__ import annotations
import torch
from torch import nn
from pathlib import Path
from importlib.util import spec_from_file_location, module_from_spec

# Load the Month 4 NLP primitives under unique module names. This avoids the
# `embeddings.py` name collision with the vector-database embedding adapters.
_NLP_DIR = Path(__file__).resolve().parents[1] / "01-nlp-basics-attention"
def _load_local_module(name: str, path: Path):
    spec = spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load module from {path}")
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

_token_embedding_module = _load_local_module("month4_token_embeddings", _NLP_DIR / "embeddings.py")
_attention_module = _load_local_module("month4_attention", _NLP_DIR / "attention.py")
TokenAndPositionEmbedding = _token_embedding_module.TokenAndPositionEmbedding
MultiHeadAttention = _attention_module.MultiHeadAttention


class EncoderBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, ff_size: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = MultiHeadAttention(hidden_size, num_heads, dropout)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(nn.Linear(hidden_size, ff_size), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ff_size, hidden_size), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        mask = attention_mask[:, None, None, :].bool() if attention_mask is not None else None
        attended, _ = self.attention(self.norm1(x), mask=mask)
        x = x + attended
        return x + self.ffn(self.norm2(x))


class TinyBertEncoder(nn.Module):
    """Bidirectional encoder stack; educational, not a checkpoint-compatible BERT."""
    def __init__(self, vocab_size: int, hidden_size: int = 64, num_heads: int = 4,
                 num_layers: int = 2, ff_size: int = 128, max_length: int = 128, dropout: float = 0.1):
        super().__init__()
        self.embedding = TokenAndPositionEmbedding(vocab_size, hidden_size, max_length, dropout)
        self.layers = nn.ModuleList([EncoderBlock(hidden_size, num_heads, ff_size, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x, attention_mask)
        return self.norm(x)


class TinyBertClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int = 2, **encoder_kwargs):
        super().__init__()
        hidden_size = encoder_kwargs.get("hidden_size", 64)
        self.encoder = TinyBertEncoder(vocab_size, **encoder_kwargs)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        hidden = self.encoder(input_ids, attention_mask)
        if attention_mask is None:
            pooled = hidden.mean(dim=1)
        else:
            weights = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        return self.classifier(pooled)


class DecoderBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, ff_size: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attention = MultiHeadAttention(hidden_size, num_heads, dropout)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.ffn = nn.Sequential(nn.Linear(hidden_size, ff_size), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(ff_size, hidden_size), nn.Dropout(dropout))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attended, _ = self.attention(self.norm1(x), causal=True)
        x = x + attended
        return x + self.ffn(self.norm2(x))


class TinyGPT(nn.Module):
    """Small causal decoder language model; input IDs predict the next token."""
    def __init__(self, vocab_size: int, hidden_size: int = 64, num_heads: int = 4,
                 num_layers: int = 2, ff_size: int = 128, max_length: int = 128, dropout: float = 0.1):
        super().__init__()
        self.max_length = max_length
        self.embedding = TokenAndPositionEmbedding(vocab_size, hidden_size, max_length, dropout)
        self.layers = nn.ModuleList([DecoderBlock(hidden_size, num_heads, ff_size, dropout) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.shape[1] > self.max_length:
            raise ValueError("sequence exceeds configured max_length")
        x = self.embedding(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.lm_head(self.norm(x))

    @torch.no_grad()
    def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 30, temperature: float = 1.0,
                 top_k: int | None = None) -> torch.Tensor:
        if temperature <= 0:
            raise ValueError("temperature must be > 0")
        self.eval()
        for _ in range(max_new_tokens):
            context = input_ids[:, -self.max_length:]
            logits = self(context)[:, -1, :] / temperature
            if top_k is not None:
                k = max(1, min(int(top_k), logits.shape[-1]))
                cutoff = torch.topk(logits, k, dim=-1).values[:, -1, None]
                logits = logits.masked_fill(logits < cutoff, float("-inf"))
            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            input_ids = torch.cat([input_ids, next_token], dim=1)
        return input_ids


if __name__ == "__main__":
    model = TinyGPT(vocab_size=40, hidden_size=32, num_heads=4, num_layers=2, max_length=32)
    x = torch.randint(0, 40, (2, 12))
    print("GPT logits:", tuple(model(x).shape))
    print("BERT encoder:", tuple(TinyBertEncoder(40, hidden_size=32, num_heads=4)(x).shape))
