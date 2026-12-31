"""Fine-tune a small pretrained sequence classifier on GLUE/SST-2 using Trainer."""
from __future__ import annotations
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="distilbert/distilbert-base-uncased")
    parser.add_argument("--output", type=Path, default=Path("artifacts/sst2-classifier"))
    parser.add_argument("--max-train", type=int, default=2000)
    parser.add_argument("--max-eval", type=int, default=500)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    try:
        import numpy as np
        import evaluate
        from datasets import load_dataset
        from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                                  DataCollatorWithPadding, Trainer, TrainingArguments)
    except ImportError as exc:
        raise SystemExit("Install optional requirements: pip install transformers datasets evaluate accelerate") from exc
    raw = load_dataset("glue", "sst2")
    train = raw["train"].select(range(min(args.max_train, len(raw["train"]))))
    valid = raw["validation"].select(range(min(args.max_eval, len(raw["validation"]))))
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    def tokenize(batch):
        return tokenizer(batch["sentence"], truncation=True, max_length=256)
    train = train.map(tokenize, batched=True)
    valid = valid.map(tokenize, batched=True)
    metric = evaluate.load("glue", "sst2")
    def compute_metrics(pred):
        logits, labels = pred
        return metric.compute(predictions=np.argmax(logits, axis=-1), references=labels)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=2)
    training_args = TrainingArguments(
        output_dir=str(args.output), learning_rate=2e-5, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, num_train_epochs=args.epochs,
        weight_decay=0.01, eval_strategy="epoch", save_strategy="epoch",
        load_best_model_at_end=True, metric_for_best_model="accuracy", report_to="none",
    )
    trainer = Trainer(model=model, args=training_args, train_dataset=train, eval_dataset=valid,
                      processing_class=tokenizer, data_collator=DataCollatorWithPadding(tokenizer),
                      compute_metrics=compute_metrics)
    trainer.train()
    print("evaluation:", trainer.evaluate())
    trainer.save_model(args.output)
    tokenizer.save_pretrained(args.output)
    print("saved:", args.output)

if __name__ == "__main__":
    main()
