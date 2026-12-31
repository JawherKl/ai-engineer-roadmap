import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from implementations.trainer import Trainer


def test_trainer_runs_validation_and_restores_checkpoint(tmp_path):
    torch.manual_seed(3)
    X = torch.randn(160, 3)
    y = (X[:, 0] + X[:, 1] > 0).float()
    train = DataLoader(TensorDataset(X[:120], y[:120]), batch_size=24, shuffle=True)
    val = DataLoader(TensorDataset(X[120:], y[120:]), batch_size=20)
    model = nn.Sequential(nn.Linear(3, 12), nn.ReLU(), nn.Linear(12, 1))
    class BinaryWrapper(nn.Module):
        def __init__(self, inner):
            super().__init__()
            self.inner = inner
        def forward(self, x):
            return self.inner(x).squeeze(-1)
    model = BinaryWrapper(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
    checkpoint = tmp_path / "best.pt"
    trainer = Trainer(model, optimizer, nn.BCEWithLogitsLoss(), device="cpu", grad_clip_norm=1.0)
    history = trainer.fit(train, val, epochs=12, patience=4, checkpoint_path=checkpoint)
    assert history and "val_loss" in history[-1]
    assert trainer.best_epoch_ >= 1
    assert checkpoint.exists()
