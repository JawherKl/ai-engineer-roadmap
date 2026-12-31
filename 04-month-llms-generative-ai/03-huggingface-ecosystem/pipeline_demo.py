"""Hugging Face pipeline quickstart with explicit, user-selectable task and model."""
from __future__ import annotations
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["sentiment", "zero-shot", "summarization", "generation"], default="sentiment")
    parser.add_argument("--model", default=None)
    parser.add_argument("--text", default="Our team resolved the production issue quickly and documented the fix.")
    args = parser.parse_args()
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise SystemExit("Install with: pip install transformers") from exc
    defaults = {
        "sentiment": "distilbert/distilbert-base-uncased-finetuned-sst-2-english",
        "zero-shot": "facebook/bart-large-mnli",
        "summarization": "sshleifer/distilbart-cnn-12-6",
        "generation": "openai-community/gpt2",
    }
    pipe = pipeline(args.task, model=args.model or defaults[args.task])
    if args.task == "zero-shot":
        result = pipe(args.text, candidate_labels=["technical support", "billing", "security", "product feedback"])
    elif args.task == "generation":
        result = pipe(args.text, max_new_tokens=50, do_sample=True, temperature=0.8)
    else:
        result = pipe(args.text, truncation=True)
    print(result)

if __name__ == "__main__":
    main()
