"""Train the tiny character-level GPT on a built-in toy corpus."""
from __future__ import annotations
import argparse
from pathlib import Path
import torch
from torch import nn
from tiny_transformer import TinyGPT

TEXT = ("language models predict the next token. attention mixes information across tokens. "
        "transformers learn useful context from data. " * 180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=48)
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "artifacts" / "tiny_gpt.pt")
    args = parser.parse_args()
    if args.steps <= 0 or args.batch_size <= 0 or args.block_size <= 1:
        parser.error("steps and batch size must be positive; block-size must be > 1")
    alphabet = sorted(set(TEXT))
    stoi = {ch: i for i, ch in enumerate(alphabet)}
    itos = {i: ch for ch, i in stoi.items()}
    encoded = torch.tensor([stoi[ch] for ch in TEXT], dtype=torch.long)
    split = int(0.9 * len(encoded))
    train_data, val_data = encoded[:split], encoded[split:]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TinyGPT(len(alphabet), hidden_size=64, num_heads=4, num_layers=2,
                    ff_size=128, max_length=args.block_size, dropout=0.0).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)

    def batch(source):
        starts = torch.randint(0, len(source) - args.block_size - 1, (args.batch_size,))
        x = torch.stack([source[s:s + args.block_size] for s in starts]).to(device)
        y = torch.stack([source[s + 1:s + args.block_size + 1] for s in starts]).to(device)
        return x, y

    for step in range(1, args.steps + 1):
        model.train()
        x, y = batch(train_data)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits.reshape(-1, len(alphabet)), y.reshape(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % max(1, args.steps // 5) == 0:
            model.eval()
            with torch.no_grad():
                vx, vy = batch(val_data)
                vloss = nn.functional.cross_entropy(model(vx).reshape(-1, len(alphabet)), vy.reshape(-1))
            print(f"step={step:4d} train_loss={loss.item():.4f} val_loss={vloss.item():.4f}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocabulary": alphabet,
                "config": {"hidden_size": 64, "num_heads": 4, "num_layers": 2,
                           "ff_size": 128, "max_length": args.block_size}}, args.output)
    prompt = torch.tensor([[stoi[ch] for ch in "language"]], dtype=torch.long, device=device)
    generated = model.generate(prompt, max_new_tokens=80, temperature=0.8, top_k=8)[0].tolist()
    print("sample:", "".join(itos[i] for i in generated))
    print("checkpoint:", args.output)

if __name__ == "__main__":
    main()
