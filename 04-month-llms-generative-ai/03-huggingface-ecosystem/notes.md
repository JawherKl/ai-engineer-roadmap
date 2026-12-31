# Hugging Face Ecosystem — Engineering Notes

## Hub, Transformers, Datasets and Tokenizers

- **Hub:** model, dataset and Space hosting with model cards, revision history and access controls. Pin a revision/commit for reproducible workloads; do not blindly trust a model repository.
- **Transformers:** configuration, tokenizer, pretrained model classes, pipelines, generation and Trainer APIs.
- **Datasets:** streaming or local/Hub datasets, splits, transformations and caching.
- **Tokenizers:** fast tokenization implementations and tokenizer training/serialization.
- **Accelerate:** device placement and distributed/mixed-precision training utilities.
- **PEFT:** adapters such as LoRA that train a small number of additional parameters instead of updating every base-model weight.

## Pipelines vs explicit model code

`pipeline()` is a convenient inference abstraction for common tasks. It bundles preprocessing, model execution and postprocessing. Use explicit `AutoTokenizer` and `AutoModel*` APIs when you need to control batching, masks, logits, generation, custom heads or serving behavior.

## Dataset processing

A typical sequence-classification path is: load dataset → tokenize with truncation → map batched preprocessing → set tensor format → define metrics → configure `TrainingArguments` → create `Trainer` → train/evaluate/save. Keep validation and test splits distinct. Never tune repeatedly against the final test set.

## Full fine-tuning and LoRA

Full fine-tuning updates all model parameters and can be expensive. LoRA freezes the base weights and learns low-rank update matrices. The trainable parameter count and adapter artifact are usually much smaller. However, adapters still need the correct base checkpoint, tokenizer, configuration and target modules. A LoRA script is not universal: module names differ by architecture, and model-specific configuration must be inspected.

## Prompt engineering foundations

A useful prompt has explicit: (1) role/task, (2) background/context, (3) input boundaries, (4) constraints, (5) output schema, and (6) examples when ambiguity remains. Iterate using a fixed test set. Avoid prompts that depend on hidden assumptions or request chain-of-thought disclosure; ask for concise reasoning summaries or verifiable outputs instead.

## Operational risks

- Model and tokenizer revisions can change; pin revisions.
- A public model can have usage limits, a license, gated weights or custom-code requirements.
- `trust_remote_code=True` runs repository code; avoid it unless reviewed and necessary.
- Dataset columns and split names vary; inspect `dataset.features` and `dataset.keys()`.
- Trainer argument names and integration APIs evolve; consult the installed version's documentation.
- Do not commit tokens, credentials, private datasets or downloaded multi-GB model weights.
