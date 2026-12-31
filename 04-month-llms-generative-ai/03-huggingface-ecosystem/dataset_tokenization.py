"""Inspect and tokenize a small public dataset from Hugging Face Datasets."""
from __future__ import annotations
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="glue")
    parser.add_argument("--subset", default="sst2")
    parser.add_argument("--model", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--split", default="train[:200]")
    parser.add_argument("--streaming", action="store_true")
    args = parser.parse_args()
    try:
        from datasets import load_dataset
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install with: pip install datasets transformers") from exc
    dataset = load_dataset(args.dataset, args.subset, split=args.split, streaming=args.streaming)
    print("columns/features:", dataset.column_names if not args.streaming else "streaming iterable")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    sample = next(iter(dataset)) if args.streaming else dataset[0]
    text = sample.get("sentence") or sample.get("text") or sample.get("content")
    if not text:
        raise ValueError(f"Could not find a text column in sample keys: {list(sample)}")
    encoded = tokenizer(text, truncation=True, max_length=128)
    print("sample:", text)
    print("tokens:", tokenizer.convert_ids_to_tokens(encoded["input_ids"]))
    print("token IDs:", encoded["input_ids"])

if __name__ == "__main__":
    main()
