# PyTorch Fundamentals — Engineering Notes

## 1. Tensor contract

A tensor is an n-dimensional array with a shape, dtype, and device. In deep-learning code, write the expected shape beside every important tensor:

- tabular batch: `[batch, features]`
- grayscale images: `[batch, channels=1, height, width]`
- RGB images: `[batch, channels=3, height, width]`
- sequence batch (batch-first): `[batch, time_steps, features]`
- multiclass logits: `[batch, classes]`
- binary logits: `[batch]` or `[batch, 1]`

A common source of bugs is mixing `float32` model inputs with `int64` categorical labels, or letting a `[batch]` tensor broadcast against `[batch, 1]` to produce `[batch, batch]`.

## 2. Autograd mental model

Operations on tensors with `requires_grad=True` create a dynamic computation graph. Calling `loss.backward()` traverses the graph and accumulates derivatives in each leaf parameter's `.grad` field. Gradients accumulate, so clear them before the next update:

```python
optimizer.zero_grad(set_to_none=True)
logits = model(features)
loss = loss_fn(logits, targets)
loss.backward()
optimizer.step()
```

Use `torch.no_grad()` during validation and inference to avoid constructing a graph. Do not call `.data` to mutate trainable parameters; use optimizer APIs or `with torch.no_grad()` for explicit updates.

## 3. `nn.Module`

A model subclasses `torch.nn.Module`, defines layers in `__init__`, and implements `forward`. Register layers as module attributes or inside `nn.Sequential`; registered parameters then appear in `model.parameters()` and move with `model.to(device)`.

Return **logits** from classification models. Pair one-output binary logits with `BCEWithLogitsLoss`; pair multi-class logits with `CrossEntropyLoss` and integer class labels. Do not apply sigmoid/softmax before those loss functions.

## 4. Dataset and DataLoader

A `Dataset` defines `__len__` and `__getitem__`. A `DataLoader` handles batching, shuffling, worker processes, and optional pinned memory. Shuffle the training loader; validation/test loaders should normally preserve order. Keep the split outside the Dataset so the test partition is not accidentally mixed into training.

## 5. Training and validation loop

A reliable loop has two explicit modes:

- Training: `model.train()`, enable gradients, clear gradients, forward, loss, backward, optional gradient clipping, optimizer step.
- Evaluation: `model.eval()` and `torch.no_grad()`, forward and loss only.

Aggregate loss weighted by the number of examples, not by averaging batch means equally when the final batch is smaller. Save the best validation checkpoint and restore it after early stopping.

## 6. Optimizer and regularization

- SGD is a useful baseline and makes the update rule visible.
- Adam/AdamW adapt step sizes using running gradient statistics; AdamW decouples weight decay from the gradient update.
- Dropout randomly masks activations while training and is disabled by `eval()`.
- BatchNorm uses batch statistics in training and running statistics in evaluation.
- Gradient clipping limits exploding gradients, particularly in recurrent networks.

## 7. Device selection

Move both the model and each batch to the same device. `torch.cuda.is_available()` checks CUDA availability; Apple Silicon can use MPS when available. CPU is a valid default for the compact exercises in this folder. Never hard-code `.cuda()` into a reusable training loop.

## 8. Reproducibility

Set Python, NumPy, and PyTorch seeds. Deterministic GPU kernels are not guaranteed across all hardware/library combinations, so record the seed, software versions, device, split strategy and model settings in the experiment report.

## 9. Checkpoints and inference

Save `state_dict` plus the model configuration and any preprocessing state needed for inference. A checkpoint without its feature order/scaler is not a complete tabular model artifact. Load weights on the target device, recreate the model with the same architecture, call `load_state_dict`, then call `eval()`.
