# Regression (Linear + Logistic) — Engineering Notes

## Linear Regression — Three Ways

1. **Normal equations** `β = (XᵀX)⁻¹ Xᵀy` — one-shot, closed-form, O(d³).
2. **Gradient descent** `β ← β − lr · Xᵀ(Xβ − y) / n` — works at scale, supports online updates.
3. **QR / SVD** — numerically stable alternative when `XᵀX` is ill-conditioned.

**Rule of thumb:** use closed-form for `d < 1,000`; use GD/SGD for everything else.

## Ridge Regression (L2)

Closed-form with regularization:
β = (XᵀX + λI)⁻¹ Xᵀy

- Handles `XᵀX` singletons / collinearity
- Shrinks coefficients toward zero
- λ controls bias–variance tradeoff
- Requires feature standardization (penalizes all features equally)

## Logistic Regression

- Model: `P(y=1|x) = σ(xᵀβ)` where `σ(z) = 1 / (1 + e⁻ᶻ)`
- Loss: **binary cross-entropy** `−[y log p + (1−y) log(1−p)]`
- Gradient: `Xᵀ(p − y) / n` — same shape as linear GD, different `p`
- No closed-form ⇒ must use iterative optimization (GD, Newton, L-BFGS)
- **Always standardize** features before LR (unscaled features ⇒ slow convergence)
- Interpretability: `exp(β_j)` = odds ratio per unit increase in `x_j`

## Polynomial Features (Nonlinearity)

Linear models become nonlinear when given nonlinear features:
[x₁, x₂] → [1, x₁, x₂, x₁², x₁x₂, x₂²]

Combinatorial blow-up — use interactively, prefer trees or splines.

## Common Pitfalls

- **Target leakage** — features that encode the label (e.g., "cancellation_date" for churn)
- **Train/test scaling leak** — fit StandardScaler on train only
- **Multicollinearity** — inflated coefficients; use VIF or drop features
- **Heteroskedasticity** — non-constant error variance; use robust SEs for inference
- **Extrapolation** — linear models extrapolate poorly; check train vs. test ranges
