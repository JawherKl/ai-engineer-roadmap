# NLP Basics & Attention — Engineering Notes

## 1. The text-to-tensor pipeline

A language model does not consume raw words. A typical path is:

`raw text → normalization → tokenization → token IDs → token embeddings + position → Transformer layers → task head`.

Tokenization is a modeling decision: it defines the units the model can represent. Word tokenization is easy to inspect but struggles with rare words and morphology. Character tokenization has a long sequence length. Subword methods (BPE, WordPiece, Unigram) trade vocabulary size against sequence length and unknown-token frequency.

## 2. Vocabulary and token IDs

A tokenizer maps token strings to integer IDs. Reserve explicit special tokens such as `[PAD]`, `[UNK]`, `[BOS]` and `[EOS]`. Padding is a batching convenience; models must mask padding positions so they do not become evidence. Unknown-token behavior must be explicit. Keep the tokenizer paired with the checkpoint that was trained using it.

## 3. Subword tokenization

Byte Pair Encoding starts from small units and repeatedly merges frequent adjacent pairs. During training, the merge order is learned from a corpus; at inference, the same merge sequence is applied deterministically. This folder includes a small character-level BPE teaching implementation. It is intentionally not a drop-in replacement for production tokenizers (Unicode byte handling, pre-tokenization, normalization and special-token rules are more involved).

## 4. Embeddings and positions

An embedding table `E ∈ R^(V×d)` maps token ID `i` to row `E[i]`. Learned token embeddings alone do not encode order. Sinusoidal or learned positional encodings add position information. In practical transformer implementations, check the layout (`batch, sequence, hidden` vs `sequence, batch, hidden`) and the embedding scaling convention.

## 5. Scaled dot-product attention

Given queries `Q`, keys `K` and values `V`:

`Attention(Q,K,V) = softmax((Q Kᵀ / sqrt(d_k)) + mask) V`.

The scale prevents dot products from growing excessively with key dimension. A padding mask suppresses invalid key positions. A causal mask suppresses future positions for autoregressive models. In this repository, boolean masks use **True = allowed / keep**. This convention is documented in the function to avoid silent mask inversions.

## 6. Multi-head attention

Multiple heads learn different projections and compute attention in parallel:

`head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)`

`MHA = Concat(head_1, …, head_h) W^O`.

The hidden size must be divisible by the number of heads in the implementation provided. Attention does not mean “the model understands” a token; attention weights are intermediate routing coefficients, not a complete explanation of model behavior.

## 7. Engineering cases

- **Support-ticket classification:** tokenize ticket text, pad batches, mask padding, classify pooled hidden states, and inspect confusion by ticket category.
- **Long policy documents:** compare chunk size and overlap; token counts—not character counts—are the real context constraint for deployed models.
- **Prompt-injection text:** treat user and retrieved text as data; do not concatenate untrusted content into privileged instruction space.

## 8. What to measure

Vocabulary size, unknown-token rate, tokens per example, truncation rate, sequence length distribution, attention memory use, throughput and padding ratio. For an application, track end-task metrics as well; attention visualization alone is not a quality metric.
