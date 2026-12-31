"""Train an LSTM on generated multivariate sequences (educational task)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from implementations import LSTMClassifier, Trainer, plot_history, resolve_device, seed_everything  # noqa: E402


def generate_sequences(n_samples: int = 1800, time_steps: int = 18, seed: int = 42):
    """Create an artificial sequence task where labels depend on trend + support load."""
    rng = np.random.default_rng(seed)
    time = np.linspace(0.0, 1.0, time_steps, dtype=np.float32)
    sequences = np.zeros((n_samples, time_steps, 3), dtype=np.float32)
    latent_risk = np.zeros(n_samples, dtype=np.float32)
    for i in range(n_samples):
        base_activity = rng.uniform(4.0, 18.0)
        activity_slope = rng.uniform(-4.0, 2.0)
        support_level = rng.uniform(0.0, 1.8)
        activity = base_activity + activity_slope * time + rng.normal(0.0, 0.8, time_steps)
        support = support_level + (0.3 * max(-activity_slope, 0.0)) * time + rng.normal(0.0, 0.15, time_steps)
        recency = 2.0 + np.maximum(0.0, 8.0 - activity) * 0.55 + 2.5 * time + rng.normal(0.0, 0.5, time_steps)
        sequences[i, :, 0] = np.maximum(activity, 0.0)
        sequences[i, :, 1] = np.maximum(support, 0.0)
        sequences[i, :, 2] = np.maximum(recency, 0.0)
        latent_risk[i] = -0.42 * activity_slope + 0.75 * support_level - 0.035 * base_activity + rng.normal(0, 0.35)
    labels = (latent_risk >= np.median(latent_risk)).astype(np.int64)
    return sequences, labels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)
    X, y = generate_sequences(seed=args.seed)
    indices = np.arange(len(y))
    train_val, test = train_test_split(indices, test_size=0.2, random_state=args.seed, stratify=y)
    train, val = train_test_split(train_val, test_size=0.25, random_state=args.seed, stratify=y[train_val])
    mean = X[train].reshape(-1, X.shape[-1]).mean(axis=0)
    std = X[train].reshape(-1, X.shape[-1]).std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean[None, None, :]) / std[None, None, :]

    def loader(idx, shuffle):
        ds = TensorDataset(torch.from_numpy(X[idx]), torch.from_numpy(y[idx].astype(np.float32)))
        return DataLoader(ds, batch_size=args.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(args.seed))

    model = LSTMClassifier(input_size=3, hidden_size=40, num_layers=1, dropout=0.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    trainer = Trainer(model, optimizer, nn.BCEWithLogitsLoss(), device=device, grad_clip_norm=1.0)
    out_dir = ROOT / "04-rnns-sequences" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    history = trainer.fit(loader(train, True), loader(val, False), epochs=args.epochs,
                          patience=4, checkpoint_path=out_dir / "sequence_lstm_best.pt")
    trainer.model.eval()
    with torch.no_grad():
        logits = trainer.model(torch.from_numpy(X[test]).to(trainer.device))
        probs = torch.sigmoid(logits)
        accuracy = float(((probs >= 0.5).cpu().numpy().astype(int) == y[test]).mean())
    plot_history(history, out_dir / "training_curves.png", "LSTM — generated sequences")
    report = {"dataset": "generated_trend_and_support_sequences", "n_train": len(train),
              "n_validation": len(val), "n_test": len(test), "test_accuracy": accuracy,
              "best_epoch": int(trainer.best_epoch_), "best_validation_loss": float(trainer.best_val_loss_),
              "device": str(trainer.device), "seed": args.seed,
              "warning": "Synthetic educational task; not a real customer event log."}
    (out_dir / "sequence_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== Month 3 — LSTM sequence classifier ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
