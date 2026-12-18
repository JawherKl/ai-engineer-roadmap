# Linear Algebra for ML — Engineering Notes

## Core Objects
- **Vector**: point/direction in ℝⁿ; embeddings, feature rows.
- **Matrix**: linear map; datasets `X ∈ ℝ^{n×d}`, weights `W`.
- **Rank**: dimension of column space; rank deficiency ⇒ non-invertible, collinear features.
- **Determinant**: volume scaling factor; `det=0` ⇒ singular.
- **Eigen-decomposition** `A = QΛQ⁻¹` (symmetric `A`: `Q` orthogonal).
- **SVD** `A = UΣVᵀ`: works for any matrix; basis for PCA, low-rank approx, pseudoinverse.

## Why It Matters in AI
| Concept | ML Application |
| :--- | :--- |
| Matrix multiplication | Forward pass, batch inference, attention scores |
| Orthogonality (Gram–Schmidt, QR) | Stable basis construction, QR decomposition |
| Eigenvalues / power iteration | PCA, spectral clustering, stability of RNN dynamics |
| SVD / low-rank approximation | Dimensionality reduction, LoRA, recommender systems |
| Least squares (`XᵀX β = Xᵀy`) | Linear regression closed-form |
| Condition number `κ(X)` | Numerical stability of regression & optimization |
| Cosine similarity | Embedding search / vector DB retrieval |

## Numerical Stability Rules
- Never invert `XᵀX` directly in production; prefer `np.linalg.lstsq` or QR/SVD.
- Check `κ(X)`; κ > 10⁶ ⇒ consider regularization or feature scaling.
- Center before PCA; standardize when features have different units.
- Orthonormal bases (`QᵀQ = I`) preserve norms and improve conditioning.

## Key Formulas
- Normal equations: `β = (XᵀX)⁻¹ Xᵀy`
- Projection onto column space: `P = X(XᵀX)⁻¹Xᵀ`, `ŷ = Py`
- PCA via SVD: center `X`, take top-`k` rows of `Vᵀ`, scores `= X V_k`
- Explained variance: `λ_i = S_i² / (n − 1)`