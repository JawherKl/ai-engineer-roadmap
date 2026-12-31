"""Run a pretrained Hugging Face model. First use may download checkpoint files."""
from __future__ import annotations
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["sentiment", "generation", "seq2seq"], default="sentiment")
    parser.add_argument("--text", default="The documentation is clear and the support team was helpful.")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise SystemExit("Install optional dependencies: pip install transformers") from exc

    if args.task == "sentiment":
        model_id = args.model or "distilbert/distilbert-base-uncased-finetuned-sst-2-english"
        pipe = pipeline("text-classification", model=model_id)
        print(pipe(args.text, truncation=True))
    elif args.task == "generation":
        model_id = args.model or "openai-community/gpt2"
        pipe = pipeline("text-generation", model=model_id)
        print(pipe(args.text, max_new_tokens=args.max_new_tokens, do_sample=True, temperature=0.8))
    else:
        model_id = args.model or "google/flan-t5-small"
        pipe = pipeline("text2text-generation", model=model_id)
        print(pipe(args.text, max_new_tokens=args.max_new_tokens))

if __name__ == "__main__":
    main()
