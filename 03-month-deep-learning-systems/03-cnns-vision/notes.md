# CNNs & Computer Vision — Engineering Notes

## 1. Why convolution?

A dense layer connects every input pixel to every output unit. A convolution applies a small learnable kernel across spatial locations. This shares weights, preserves local neighbourhood structure, and is much more parameter-efficient for images.

A 2-D convolution takes an input `[N, C_in, H, W]` and produces `[N, C_out, H_out, W_out]`. For kernel size `K`, padding `P`, stride `S` and dilation `D`:

\[
H_{out}=\left\lfloor\frac{H+2P-D(K-1)-1}{S}+1\right\rfloor
\]

(and analogously for width).

## 2. CNN building blocks

- `Conv2d`: learns local spatial filters.
- `ReLU`: adds nonlinearity.
- `BatchNorm2d`: normalizes channel activations using batch/running statistics.
- `MaxPool2d`: reduces spatial resolution and increases the receptive field of later layers.
- `AdaptiveAvgPool2d`: maps different input sizes to a fixed output size.
- `Dropout`: regularizes fully connected layers during training.
- `Linear`: maps the learned feature representation to class logits.

The example is intentionally compact: two convolution blocks followed by adaptive pooling and a classifier head. The final layer returns ten logits; `CrossEntropyLoss` handles the softmax/log-likelihood calculation internally.

## 3. Image data contracts

Image tensors are channel-first. The example uses grayscale 8×8 images: `[batch, 1, 8, 8]`, `float32`, pixel values scaled to [0, 1]. Labels are integer class IDs (`torch.int64`). Do not confuse a batch dimension with an image channel dimension.

The scikit-learn digits dataset is included with scikit-learn and requires no download. It contains low-resolution handwritten digit images; it is designed for compact experimentation and reproducibility, not a high-resolution vision benchmark.

## 4. Training hygiene

- Keep validation and test images out of training transformations that estimate dataset statistics.
- Use `model.train()` for training and `model.eval()` for evaluation.
- Use `torch.no_grad()` for evaluation/inference.
- Track per-epoch train and validation loss to diagnose under/over-fitting.
- Report test accuracy only after choosing architecture/settings on the training/validation partitions.
- Save the model state and preprocessing assumptions together.

## 5. What to inspect

1. Confirm the input/output shapes at each convolution and pooling block.
2. Compare train and validation loss. A near-zero train loss with worsening validation loss is overfitting.
3. Inspect class-wise performance or a confusion matrix; accuracy alone can hide digit confusions.
4. Change one design variable at a time (channels, kernel, dropout, learning rate) and record the seed/settings.
