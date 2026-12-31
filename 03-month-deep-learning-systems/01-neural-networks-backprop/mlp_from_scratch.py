"""A small binary MLP implemented with NumPy only (manual forward/backward passes).

Run from the Month 3 directory:
    python 01-neural-networks-backprop/mlp_from_scratch.py
"""
from __future__ import annotations

import argparse
from typing import Callable

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    positive = z >= 0
    out[positive] = 1.0 / (1.0 + np.exp(-z[positive]))
    exp_z = np.exp(z[~positive])
    out[~positive] = exp_z / (1.0 + exp_z)
    return out


def _activation(name: str, z: np.ndarray) -> np.ndarray:
    if name == "relu":
        return np.maximum(z, 0.0)
    if name == "sigmoid":
        return _sigmoid(z)
    if name == "tanh":
        return np.tanh(z)
    if name == "gelu":
        c = np.sqrt(2.0 / np.pi)
        u = c * (z + 0.044715 * z**3)
        return 0.5 * z * (1.0 + np.tanh(u))
    raise ValueError(f"Unsupported activation: {name}")


def _activation_grad(name: str, z: np.ndarray) -> np.ndarray:
    if name == "relu":
        return (z > 0.0).astype(float)
    if name == "sigmoid":
        s = _sigmoid(z)
        return s * (1.0 - s)
    if name == "tanh":
        t = np.tanh(z)
        return 1.0 - t**2
    if name == "gelu":
        c = np.sqrt(2.0 / np.pi)
        u = c * (z + 0.044715 * z**3)
        t = np.tanh(u)
        du = c * (1.0 + 3.0 * 0.044715 * z**2)
        return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t**2) * du
    raise ValueError(f"Unsupported activation: {name}")


def binary_cross_entropy_with_logits(logits: np.ndarray, y: np.ndarray) -> float:
    logits = np.asarray(logits, dtype=float).reshape(-1, 1)
    y = np.asarray(y, dtype=float).reshape(-1, 1)
    if logits.shape != y.shape:
        raise ValueError(f"logits and targets must have the same shape: {logits.shape} vs {y.shape}")
    return float(np.mean(np.maximum(logits, 0.0) - logits * y + np.log1p(np.exp(-np.abs(logits)))))


class PerceptronClassifier:
    """Classic online perceptron for linearly separable binary data."""

    def __init__(self, learning_rate: float = 0.1, epochs: int = 50):
        if learning_rate <= 0 or epochs < 1:
            raise ValueError("learning_rate must be > 0 and epochs must be >= 1")
        self.learning_rate = float(learning_rate)
        self.epochs = int(epochs)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PerceptronClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int).reshape(-1)
        if X.ndim != 2 or len(X) != len(y) or not set(np.unique(y)).issubset({0, 1}):
            raise ValueError("Expected X=[n_samples,n_features] and binary y")
        self.weights_ = np.zeros(X.shape[1], dtype=float)
        self.bias_ = 0.0
        for _ in range(self.epochs):
            errors = 0
            for xi, target in zip(X, y):
                pred = int(xi @ self.weights_ + self.bias_ >= 0.0)
                update = self.learning_rate * (int(target) - pred)
                if update:
                    self.weights_ += update * xi
                    self.bias_ += update
                    errors += 1
            if errors == 0:
                break
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        return (X @ self.weights_ + self.bias_ >= 0.0).astype(int)


class MLPBinaryClassifier:
    """Fully connected binary classifier with manually derived gradients."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = (32, 16),
        activation: str = "relu",
        learning_rate: float = 0.03,
        l2: float = 0.0,
        seed: int = 42,
    ):
        if input_dim < 1 or any(width < 1 for width in hidden_dims):
            raise ValueError("All layer dimensions must be positive")
        if activation not in {"relu", "gelu", "sigmoid", "tanh"}:
            raise ValueError("activation must be relu, gelu, sigmoid or tanh")
        if learning_rate <= 0 or l2 < 0:
            raise ValueError("learning_rate must be > 0 and l2 must be >= 0")
        self.input_dim = int(input_dim)
        self.hidden_dims = tuple(int(v) for v in hidden_dims)
        self.activation = activation
        self.learning_rate = float(learning_rate)
        self.l2 = float(l2)
        self.seed = int(seed)
        self._initialize()

    def _initialize(self) -> None:
        rng = np.random.default_rng(self.seed)
        dims = (self.input_dim,) + self.hidden_dims + (1,)
        self.weights_: list[np.ndarray] = []
        self.biases_: list[np.ndarray] = []
        for fan_in, fan_out in zip(dims[:-1], dims[1:]):
            if self.activation == "relu":
                scale = np.sqrt(2.0 / fan_in)  # He initialization
            else:
                scale = np.sqrt(2.0 / (fan_in + fan_out))  # Xavier initialization
            self.weights_.append(rng.normal(0.0, scale, size=(fan_in, fan_out)))
            self.biases_.append(np.zeros((1, fan_out), dtype=float))

    def _forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        activations = [np.asarray(X, dtype=float)]
        pre_activations: list[np.ndarray] = []
        a = activations[0]
        for layer, (weight, bias) in enumerate(zip(self.weights_, self.biases_)):
            z = a @ weight + bias
            pre_activations.append(z)
            if layer == len(self.weights_) - 1:
                a = z  # final layer emits logits
            else:
                a = _activation(self.activation, z)
            activations.append(a)
        return a, activations, pre_activations

    def _loss_and_gradients(self, X: np.ndarray, y: np.ndarray) -> tuple[float, list[np.ndarray], list[np.ndarray]]:
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        logits, activations, pre_activations = self._forward(X)
        n = len(X)
        if len(y) != n:
            raise ValueError("X and y have different sample counts")
        data_loss = binary_cross_entropy_with_logits(logits, y)
        reg_loss = 0.5 * self.l2 * sum(float(np.sum(w * w)) for w in self.weights_)
        delta = (_sigmoid(logits) - y) / max(n, 1)
        grad_w: list[np.ndarray] = [np.empty_like(w) for w in self.weights_]
        grad_b: list[np.ndarray] = [np.empty_like(b) for b in self.biases_]
        for layer in reversed(range(len(self.weights_))):
            grad_w[layer] = activations[layer].T @ delta + self.l2 * self.weights_[layer]
            grad_b[layer] = np.sum(delta, axis=0, keepdims=True)
            if layer > 0:
                delta = (delta @ self.weights_[layer].T) * _activation_grad(
                    self.activation, pre_activations[layer - 1]
                )
        return data_loss + reg_loss, grad_w, grad_b

    def _loss(self, X: np.ndarray, y: np.ndarray) -> float:
        logits, _, _ = self._forward(np.asarray(X, dtype=float))
        return binary_cross_entropy_with_logits(logits, y) + 0.5 * self.l2 * sum(
            float(np.sum(w * w)) for w in self.weights_
        )

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
        epochs: int = 100,
        batch_size: int = 64,
        seed: int | None = None,
    ) -> "MLPBinaryClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if X.ndim != 2 or X.shape[1] != self.input_dim or len(X) != len(y):
            raise ValueError("X must be [n_samples,input_dim] and y must match its first dimension")
        if epochs < 1 or batch_size < 1:
            raise ValueError("epochs and batch_size must be >= 1")
        if (X_val is None) != (y_val is None):
            raise ValueError("Provide both X_val and y_val, or neither")
        rng = np.random.default_rng(self.seed if seed is None else seed)
        self.history_: list[dict[str, float]] = []
        for epoch in range(1, epochs + 1):
            order = rng.permutation(len(X))
            for start in range(0, len(X), batch_size):
                idx = order[start : start + batch_size]
                _, grad_w, grad_b = self._loss_and_gradients(X[idx], y[idx])
                for layer in range(len(self.weights_)):
                    self.weights_[layer] -= self.learning_rate * grad_w[layer]
                    self.biases_[layer] -= self.learning_rate * grad_b[layer]
            row = {"epoch": float(epoch), "train_loss": self._loss(X, y)}
            row["train_accuracy"] = float(np.mean(self.predict(X) == y.astype(int)))
            if X_val is not None and y_val is not None:
                row["val_loss"] = self._loss(X_val, y_val)
                row["val_accuracy"] = float(np.mean(self.predict(X_val) == np.asarray(y_val).astype(int)))
            self.history_.append(row)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits, _, _ = self._forward(np.asarray(X, dtype=float))
        return _sigmoid(logits).reshape(-1)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)


def numerical_gradient_check(model: MLPBinaryClassifier, X: np.ndarray, y: np.ndarray, epsilon: float = 1e-5) -> dict[str, float]:
    """Check one weight and one bias derivative using central finite differences."""
    _, grad_w, grad_b = model._loss_and_gradients(X, y)
    checks: dict[str, float] = {}
    parameters = [("weight", model.weights_[0], grad_w[0], (0, 0)),
                  ("bias", model.biases_[0], grad_b[0], (0, 0))]
    for name, parameter, analytical, index in parameters:
        original = float(parameter[index])
        parameter[index] = original + epsilon
        loss_plus = model._loss(X, y)
        parameter[index] = original - epsilon
        loss_minus = model._loss(X, y)
        parameter[index] = original
        numerical = (loss_plus - loss_minus) / (2.0 * epsilon)
        absolute = abs(float(analytical[index]) - numerical)
        denominator = max(1e-8, abs(float(analytical[index])) + abs(numerical))
        checks[f"{name}_relative_error"] = absolute / denominator
    return checks


def _demo_data(seed: int = 7, n: int = 1200) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    # A curved decision boundary makes the task non-linearly separable.
    score = X[:, 0] ** 2 + 0.8 * X[:, 1] - 0.35 + rng.normal(0, 0.15, size=n)
    y = (score > 0.7).astype(int)
    return X, y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    X, y = _demo_data(seed=args.seed)
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(X))
    train_idx, val_idx, test_idx = order[:840], order[840:1020], order[1020:]
    mean, std = X[train_idx].mean(0), X[train_idx].std(0)
    std[std == 0] = 1.0
    Xs = (X - mean) / std
    model = MLPBinaryClassifier(2, (24, 12), activation="gelu", learning_rate=0.03, l2=1e-4, seed=args.seed)
    check = numerical_gradient_check(model, Xs[train_idx[:8]], y[train_idx[:8]])
    model.fit(Xs[train_idx], y[train_idx], Xs[val_idx], y[val_idx], epochs=args.epochs, batch_size=64)
    accuracy = float(np.mean(model.predict(Xs[test_idx]) == y[test_idx]))
    print("=== NumPy MLP — manual backpropagation ===")
    print(f"Activation: {model.activation} | Parameters: {sum(w.size + b.size for w, b in zip(model.weights_, model.biases_)):,}")
    print(f"Gradient check: {check}")
    print(f"Final train loss: {model.history_[-1]['train_loss']:.4f}")
    print(f"Final validation loss: {model.history_[-1]['val_loss']:.4f}")
    print(f"Held-out accuracy: {accuracy:.3f}")
    if max(check.values()) > 1e-5:
        raise SystemExit("Gradient check failed; inspect the backward pass.")


if __name__ == "__main__":
    main()
