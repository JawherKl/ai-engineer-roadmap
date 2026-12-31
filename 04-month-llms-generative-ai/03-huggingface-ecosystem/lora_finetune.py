"""Illustrative LoRA fine-tuning for a causal LM on a local plain-text file.

The default target module is for GPT-2-style Conv1D attention (`c_attn`). Other
architectures need their own inspected target module names and may need config changes.
"""
from __future__ import annotations
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="openai-community/gpt2")
    parser.add_argument("--text-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("artifacts/gpt2-lora-adapter"))
    parser.add_argument("--target-modules", default="c_attn", help="comma-separated module names; inspect model before using")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=float, default=1.0)
    args = parser.parse_args()
    if not args.text_file.exists():
        raise SystemExit(f"Text file not found: {args.text_file}")
    try:
        from datasets import Dataset
        from transformers import AutoTokenizer, AutoModelForCausalLM, DataCollatorForLanguageModeling, Trainer, TrainingArguments
        from peft import LoraConfig, TaskType, get_peft_model
    except ImportError as exc:
        raise SystemExit("Install with: pip install transformers datasets accelerate peft") from exc
    texts = [line.strip() for line in args.text_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not texts:
        raise SystemExit("Text file contains no non-empty lines")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dataset = Dataset.from_dict({"text": texts})
    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=args.max_length)
    tokenized = dataset.map(tokenize, batched=True, remove_columns=["text"])
    model = AutoModelForCausalLM.from_pretrained(args.model)
    target_modules = [x.strip() for x in args.target_modules.split(",") if x.strip()]
    config = LoraConfig(task_type=TaskType.CAUSAL_LM, r=8, lora_alpha=16, lora_dropout=0.05,
                        target_modules=target_modules, bias="none",
                        fan_in_fan_out=("c_attn" in target_modules))
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    training_args = TrainingArguments(output_dir=str(args.output), per_device_train_batch_size=2,
                                      num_train_epochs=args.epochs, learning_rate=2e-4,
                                      logging_steps=5, save_strategy="epoch", report_to="none")
    trainer = Trainer(model=model, args=training_args, train_dataset=tokenized,
                      data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False))
    trainer.train()
    model.save_pretrained(args.output)
    tokenizer.save_pretrained(args.output)
    print("Adapter saved:", args.output)

if __name__ == "__main__":
    main()
