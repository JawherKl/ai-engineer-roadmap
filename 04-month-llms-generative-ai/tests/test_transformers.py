import torch
from tiny_transformer import TinyGPT, TinyBertEncoder, TinyBertClassifier


def test_tiny_gpt_logits_and_generation():
    model = TinyGPT(vocab_size=25, hidden_size=32, num_heads=4, num_layers=1, max_length=16, dropout=0.0)
    inputs = torch.randint(0, 25, (2, 8))
    assert model(inputs).shape == (2, 8, 25)
    generated = model.generate(inputs[:1, :3], max_new_tokens=2, top_k=5)
    assert generated.shape == (1, 5)


def test_bert_encoder_and_classifier():
    ids = torch.randint(0, 30, (3, 7))
    mask = torch.ones_like(ids)
    encoder = TinyBertEncoder(30, hidden_size=32, num_heads=4, num_layers=1)
    assert encoder(ids, mask).shape == (3, 7, 32)
    classifier = TinyBertClassifier(30, num_classes=3, hidden_size=32, num_heads=4, num_layers=1)
    assert classifier(ids, mask).shape == (3, 3)
