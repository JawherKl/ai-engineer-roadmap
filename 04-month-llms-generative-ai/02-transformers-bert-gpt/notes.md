# Transformers: BERT, GPT and T5 — Engineering Notes

## 1. The Transformer block

A standard block combines attention, residual connections, normalization and a position-wise feed-forward network. In a pre-normalization design:

`x ← x + Attention(LayerNorm(x))`

`x ← x + FFN(LayerNorm(x))`.

The exact order, normalization, activation, positional method and attention implementation vary by model family. Do not assume every model named “Transformer” is architecturally identical.

## 2. Encoder-only: BERT

BERT uses bidirectional self-attention: each token can use context on both sides (subject to padding masks). It is commonly used for classification, token labeling and embeddings. Its original pretraining objectives included masked language modeling and next sentence prediction; modern BERT-family variants differ. BERT is not a left-to-right text generator by default.

## 3. Decoder-only: GPT

GPT uses causal self-attention: position `t` can attend to positions `≤ t`, not future tokens. Training predicts the next token, usually with a shifted cross-entropy target. Generation repeatedly appends a token and recomputes or caches model states. Sampling temperature and top-k/top-p change diversity; greedy decoding is deterministic but can be repetitive.

## 4. Encoder-decoder: T5

T5 has a bidirectional encoder and an autoregressive decoder. Decoder cross-attention reads encoder representations of the input. It is naturally suited to text-to-text tasks such as translation, summarization and instruction-style generation. This repository explains T5 and demonstrates a pretrained sequence-to-sequence checkpoint with Hugging Face; it does not claim the teaching model is a faithful reproduction of every T5 detail.

## 5. Masks and labels

- Padding masks prevent attending to padding keys.
- Causal masks prevent a decoder from seeing future tokens.
- In language-model training, the target is typically the input shifted by one token.
- Ignore padding labels (often `-100` in Hugging Face loss APIs) so padding does not contribute to loss.

## 6. Tiny models vs pretrained models

The tiny model in this folder is for inspecting architecture and training mechanics. It is not expected to match a pretrained checkpoint. The pretrained script uses a small, public model ID as a starting point, but first-run downloads, licensing, model availability and device memory are external dependencies.

## 7. Practical evaluation

For classification: macro-F1, per-class precision/recall, calibration, confusion matrix and subgroup checks. For generation: task success, exact/semantic match where appropriate, hallucination/unsupported-claim rate, toxicity or policy checks where relevant, latency, tokens per second and cost per request. Perplexity measures next-token fit; it is not a complete measure of helpfulness or factuality.
