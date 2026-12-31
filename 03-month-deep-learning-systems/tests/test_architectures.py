import torch

from cnn import DigitCNN
from implementations.sequence_models import LSTMClassifier, RNNClassifier
from implementations.models import TabularMLP


def test_tabular_mlp_logits_shape():
    model = TabularMLP(input_dim=11)
    assert model(torch.randn(7, 11)).shape == (7,)


def test_cnn_output_shape():
    model = DigitCNN(num_classes=10)
    assert model(torch.randn(5, 1, 8, 8)).shape == (5, 10)


def test_rnn_and_lstm_support_batch_first_and_lengths():
    x = torch.randn(4, 9, 3)
    lengths = torch.tensor([9, 7, 5, 8])
    models = (
        RNNClassifier(3, hidden_size=12),
        LSTMClassifier(3, hidden_size=12),
        RNNClassifier(3, hidden_size=12, num_layers=2, bidirectional=True, dropout=0.1),
        LSTMClassifier(3, hidden_size=12, num_layers=2, bidirectional=True, dropout=0.1),
    )
    for model in models:
        assert model(x).shape == (4,)
        assert model(x, lengths=lengths).shape == (4,)
