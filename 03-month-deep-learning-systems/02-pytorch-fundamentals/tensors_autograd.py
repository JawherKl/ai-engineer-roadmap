"""Runnable demonstration of tensors, autograd, Dataset and DataLoader."""
from __future__ import annotations

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def main() -> None:
    print("=== Tensor basics ===")
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    w = torch.tensor([[0.2], [-0.4]], dtype=torch.float32, requires_grad=True)
    b = torch.tensor([0.1], dtype=torch.float32, requires_grad=True)
    y = x @ w + b
    loss = (y**2).mean()
    loss.backward()
    print(f"x shape={tuple(x.shape)} dtype={x.dtype} device={x.device}")
    print(f"output shape={tuple(y.shape)} loss={loss.item():.4f}")
    print(f"dL/dw={w.grad.flatten().tolist()} | dL/db={b.grad.tolist()}")

    print("\n=== nn.Module and DataLoader ===")
    features = torch.randn(128, 4)
    targets = (features[:, 0] - 0.5 * features[:, 1] > 0).float()
    loader = DataLoader(TensorDataset(features, targets), batch_size=32, shuffle=True)
    model = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Linear(16, 1)).to("cpu")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    criterion = nn.BCEWithLogitsLoss()
    for epoch in range(1, 4):
        model.train()
        total = 0.0
        seen = 0
        for batch_x, batch_y in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_x).squeeze(-1)
            batch_loss = criterion(logits, batch_y)
            batch_loss.backward()
            optimizer.step()
            total += batch_loss.item() * len(batch_x)
            seen += len(batch_x)
        print(f"epoch={epoch} train_loss={total / seen:.4f}")
    model.eval()
    with torch.no_grad():
        predicted = (torch.sigmoid(model(features).squeeze(-1)) >= 0.5).float()
        print(f"training-set accuracy={float((predicted == targets).float().mean()):.3f}")


if __name__ == "__main__":
    main()
