"""Train and evaluate a CNN on scikit-learn's bundled handwritten digits."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from implementations import Trainer, plot_history, resolve_device, seed_everything  # noqa: E402
from cnn import DigitCNN  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    seed_everything(args.seed)
    device = resolve_device(args.device)

    data = load_digits()
    X = data.images.astype(np.float32)[:, None, :, :] / 16.0
    y = data.target.astype(np.int64)
    all_idx = np.arange(len(y))
    train_val_idx, test_idx = train_test_split(all_idx, test_size=0.2, random_state=args.seed, stratify=y)
    train_idx, val_idx = train_test_split(train_val_idx, test_size=0.2, random_state=args.seed, stratify=y[train_val_idx])

    def loader(indices, shuffle):
        tensors = TensorDataset(torch.from_numpy(X[indices]), torch.from_numpy(y[indices]))
        generator = torch.Generator().manual_seed(args.seed)
        return DataLoader(tensors, batch_size=args.batch_size, shuffle=shuffle, generator=generator)

    model = DigitCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    trainer = Trainer(model, optimizer, nn.CrossEntropyLoss(), device=device, grad_clip_norm=2.0)
    out_dir = HERE / "03-cnns-vision" / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    history = trainer.fit(loader(train_idx, True), loader(val_idx, False), epochs=args.epochs,
                          patience=4, checkpoint_path=out_dir / "digits_cnn_best.pt")

    trainer.model.eval()
    test_x = torch.from_numpy(X[test_idx]).to(trainer.device)
    test_y = torch.from_numpy(y[test_idx]).to(trainer.device)
    with torch.no_grad():
        logits = trainer.model(test_x)
        predictions = logits.argmax(dim=1)
        accuracy = float((predictions == test_y).float().mean().item())
    plot_history(history, out_dir / "training_curves.png", "CNN — handwritten digits")
    report = {
        "dataset": "sklearn.datasets.load_digits",
        "n_train": int(len(train_idx)), "n_validation": int(len(val_idx)), "n_test": int(len(test_idx)),
        "test_accuracy": accuracy, "best_epoch": int(trainer.best_epoch_),
        "best_validation_loss": float(trainer.best_val_loss_), "device": str(trainer.device),
        "seed": args.seed, "epochs_requested": args.epochs,
    }
    (out_dir / "digits_cnn_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    torch.save({"model_state_dict": trainer.model.state_dict(), "num_classes": 10,
                "input_shape": [1, 8, 8], "pixel_scale": 16.0}, out_dir / "digits_cnn_inference.pt")
    print("=== Month 3 — CNN handwritten-digit classifier ===")
    print(json.dumps(report, indent=2))
    print(f"Artifacts: {out_dir}")


if __name__ == "__main__":
    main()
