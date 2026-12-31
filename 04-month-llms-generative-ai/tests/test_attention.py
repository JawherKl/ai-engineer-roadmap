import torch
from attention import scaled_dot_product_attention, MultiHeadAttention


def test_attention_weights_sum_to_one_and_mask_future():
    q = torch.randn(1, 1, 4, 8)
    out, weights = scaled_dot_product_attention(q, q, q, mask=torch.ones(4, 4, dtype=torch.bool).tril())
    assert out.shape == q.shape
    assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)), atol=1e-6)
    assert torch.count_nonzero(torch.triu(weights[0, 0], diagonal=1)) == 0


def test_multihead_attention_shapes_and_causal_mask():
    layer = MultiHeadAttention(32, 4)
    x = torch.randn(2, 6, 32)
    result, weights = layer(x, causal=True)
    assert result.shape == (2, 6, 32)
    assert weights.shape == (2, 4, 6, 6)
    assert torch.count_nonzero(torch.triu(weights, diagonal=1)) == 0
