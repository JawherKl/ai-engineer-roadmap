# Optimization — Engineering Notes

## Why It Matters

Every ML model is a solution to `min_θ L(θ)`. The optimizer decides **how fast** you reach a good solution, and **whether** you reach it at all.

## The Loss Landscape

- **Convex** (linear/logistic regression, SVM) → single global minimum; vanilla GD works
- **Non-convex** (neural networks) → saddle points, plateaus; need adaptive methods

## Gradient Descent Variants

### Vanilla GD
`θ ← θ − η · ∇L(θ)`
- Simple, predictable
- Sensitive to learning rate `η`: too small = slow, too large = divergence
- **Rule**: for L-smooth functions, `η ≤ 1/L` guarantees decrease

### Momentum
`v ← βv + ∇L(θ)`, `θ ← θ − η·v` (β ≈ 0.9)
- Accumulates velocity → faster in consistent directions
- Smooths out noise → better on stochastic objectives
- Dampens oscillation in ravines

### RMSprop
`s ← βs + (1−β)∇L²`, `θ ← θ − η·∇L / (√s + ε)` (β ≈ 0.999)
- Per-parameter adaptive step
- Damps high-variance directions

### Adam
`m ← β₁m + (1−β₁)∇L` (momentum)
`v ← β₂v + (1−β₂)∇L²` (RMSprop)
`m̂ = m / (1−β₁ᵗ)`, `v̂ = v / (1−β₂ᵗ)` (bias correction)
`θ ← θ − η · m̂ / (√v̂ + ε)`
- Default: β₁=0.9, β₂=0.999, ε=1e-8
- **Works out of the box** on most problems
- Bias correction matters early in training

## Learning Rate Schedules

| Schedule | Formula | Use Case |
| :--- | :--- | :--- |
| Step decay | `η · 0.5^(epoch/step)` | Classic CNN training |
| Cosine annealing | `η_min + 0.5(η_max−η_min)(1+cos(πt/T))` | Modern default for DL |
| Warmup + cosine | linear ramp → cosine | Transformers, LLMs |
| ReduceLROnPlateau | divide on plateau | Unknown schedules |

## Practical Rules of Thumb

1. **Standardize inputs** before GD-based training (LR especially).
2. **Tune learning rate first** — orders of magnitude matter more than architecture.
3. **Monitor loss curve** every epoch; if rising, lr too high; if flat, lr too low.
4. **Gradient clipping** for RNNs/Transformers (clip norm to 1.0).
5. **Adam on default** when unsure; SGD+momentum often generalizes better in vision.
6. **Batch size affects effective LR** — linear scaling rule: `η_new = η_old · (bs_new / bs_old)`.

## Tests for Your Optimizer

- Fit a **quadratic** `f(x) = xᵀAx − bᵀx` → compare to closed-form `A⁻¹b`
- Fit **Rosenbrock** `(1−x)² + 100(y−x²)²` → curvature stress test
- **Adam should beat vanilla GD** on Rosenbrock within the same iteration budget