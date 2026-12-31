"""Compact reference for encoder-only, decoder-only and encoder-decoder families."""
MODEL_FAMILIES = {
    "BERT": {
        "architecture": "encoder-only",
        "attention": "bidirectional self-attention (padding masked)",
        "training_pattern": "masked language modeling (original BERT pretraining)",
        "common_tasks": ["classification", "token classification", "retrieval embeddings"],
        "generation": "not autoregressive by default",
    },
    "GPT": {
        "architecture": "decoder-only",
        "attention": "causal self-attention",
        "training_pattern": "next-token prediction",
        "common_tasks": ["completion", "chat", "code generation"],
        "generation": "autoregressive left-to-right",
    },
    "T5": {
        "architecture": "encoder-decoder",
        "attention": "bidirectional encoder + causal decoder + cross-attention",
        "training_pattern": "text-to-text denoising / span corruption in original T5",
        "common_tasks": ["translation", "summarization", "text-to-text tasks"],
        "generation": "autoregressive decoder conditioned on encoder output",
    },
}

if __name__ == "__main__":
    for name, details in MODEL_FAMILIES.items():
        print(f"\n{name} ({details['architecture']})")
        for key, value in details.items():
            if key != "architecture":
                print(f"  {key}: {value}")
