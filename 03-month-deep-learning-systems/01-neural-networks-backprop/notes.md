# Neural Networks & Backpropagation — Engineering Notes

## 1. From a perceptron to an MLP

A perceptron computes a weighted sum plus a bias and applies a threshold:

\[
z = x^T w + b, \qquad \hat y = \mathbb{1}[z \ge 0].
\]

It can represent a linear decision boundary. An MLP stacks affine transformations and nonlinearities:

\[
a^{(0)} = x,\qquad z^{(l)} = a^{(l-1)}W^{(l)} + b^{(l)},\qquad a^{(l)} = \phi(z^{(l)}).
\]

Without nonlinear activations, multiple linear layers collapse into one linear transformation. Nonlinearity is what lets a network represent more complex functions.

## 2. Activation functions

- **Sigmoid:** \(\sigma(x)=1/(1+e^{-x})\). Useful for interpreting a binary output probability; hidden sigmoid units can saturate and produce small gradients.
- **ReLU:** \(\max(0,x)\). Cheap and widely used; a unit can become inactive for inputs that are always negative.
- **GELU:** smooth gating, commonly used in modern architectures. This repository uses the tanh approximation.
- **Tanh:** bounded to [-1, 1], zero-centred, but can also saturate.

The NumPy implementation supports ReLU, approximate GELU, sigmoid and tanh hidden activations. Its binary output is a **logit**; sigmoid is applied only when converting logits to probabilities.

## 3. Choosing a loss function

- **Mean squared error (MSE):** common for regression with continuous targets.
- **Binary cross-entropy:** binary classification; in PyTorch prefer `BCEWithLogitsLoss` when the model returns logits.
- **Categorical cross-entropy:** single-label multi-class classification; in PyTorch use `CrossEntropyLoss` with raw class logits and integer class IDs.

Do not apply sigmoid or softmax before a loss that already performs the corresponding log-probability calculation internally.

## 3. Binary cross-entropy from logits

For a binary target \(y\in\{0,1\}\) and logit \(z\):

\[
\ell(z,y)=\max(z,0)-zy+\log(1+e^{-|z|}).
\]

This stable form avoids directly computing `log(sigmoid(z))`, which can underflow for large-magnitude logits. Its derivative with respect to the logit is \(\sigma(z)-y\).

## 4. Backpropagation

Backpropagation is the chain rule applied efficiently from the output layer toward the input. For a mini-batch of size \(m\), with binary cross-entropy:

\[
\delta^{(L)} = (\sigma(z^{(L)})-y)/m,
\]

\[
\nabla_{W^{(l)}}L=(a^{(l-1)})^T\delta^{(l)}+\lambda W^{(l)},\qquad
\delta^{(l-1)}=\delta^{(l)}(W^{(l)})^T\odot\phi'(z^{(l-1)}).
\]

The code caches activations and pre-activations during the forward pass, computes the output error, then walks backward through the layers. Bias gradients are the sum of the layer's error terms.

## 5. Initialization and optimization

- **He initialization:** variance scaled by `2 / fan_in`; a strong default for ReLU-like layers.
- **Xavier/Glorot initialization:** balances signal variance across a layer and is suitable for tanh/sigmoid-style activations.
- **SGD:** updates parameters using mini-batch gradients. A learning rate that is too high can diverge; one that is too low converges slowly.
- **L2 regularization:** adds `0.5 * lambda * sum(W**2)` to the loss and `lambda * W` to weight gradients. Biases are not regularized here.

## 6. Gradient checking

A correct-looking loss curve does not prove your backward pass is correct. Compare one analytical derivative with a central finite-difference approximation:

\[
\frac{\partial L}{\partial \theta_i}\approx\frac{L(\theta_i+\epsilon)-L(\theta_i-\epsilon)}{2\epsilon}.
\]

Use a tiny network and a small epsilon (the tests use `1e-5`). Compare relative error, not only absolute error, because gradient magnitudes vary.

## 7. Engineering traps

- Keep feature and label shapes explicit; accidental broadcasting can silently turn `[N]` into `[N, N]`.
- Use logits with a stable loss; do not clip probabilities to hide numerical instability.
- Standardize using training statistics only.
- Shuffle training mini-batches but never shuffle validation/test data for reporting.
- Track both training and validation metrics. A widening gap is a warning for overfitting.
- A network with more parameters is not automatically a better model than a tree on a small tabular dataset.
