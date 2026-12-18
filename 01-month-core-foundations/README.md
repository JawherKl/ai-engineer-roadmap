# Month 1 — Core Foundations

> Goal: Build the mathematical, programming, and statistical bedrock required to engineer AI systems — and prove it with a real value-engineering case.

## 🎯 Learning Objectives

- [ ] Write vectorized, memory-efficient Python with NumPy & Pandas
- [ ] Apply linear algebra (orthogonalization, SVD/PCA, least squares, conditioning)
- [ ] Use statistics correctly (CIs, hypothesis tests, bootstrap, A/B sizing)
- [ ] Work with professional Git/GitHub workflows
- [ ] Deliver a quantified business-impact analysis (Value Engineering Case)

## 📚 Referenced Resources

- ⭐ Stanford CS106A — Programming Methodology (Python fundamentals)
- ⭐ *Mathematics for Machine Learning* — Deisenroth, Faisal, Ong (Ch. 2–4, 6)

## 🗓️ Suggested 4-Week Pacing

| Week | Focus | Deliverable |
| :--- | :--- | :--- |
| 1 | Python + NumPy + Pandas | `exercises.py` passes all demos |
| 2 | Linear Algebra | `linear_algebra.py` implemented & verified vs NumPy |
| 3 | Statistics + Git | `stats_toolkit.py` + PR workflow practiced |
| 4 | Mini-Project | Value Engineering Report (`outputs/month1_value_report.json`) |

## ▶️ How to Run

```bash
cd 01-month-core-foundations
pip install -r requirements.txt

python 01-python-numpy-pandas/exercises.py
python 02-linear-algebra/linear_algebra.py
python 03-statistics-probability/stats_toolkit.py

cd mini-project
python run_analysis.py
```

## ✅ Acceptance Criteria

- [ ] All three scripts run cleanly with printed verification output
- [ ] PCA implementation matches `np.linalg.svd` explained variance
- [ ] OLS via normal equations matches `np.linalg.lstsq` coefficients
- [ ] Value report includes: segment size, churn-rate CI, expected saved customers, annualized revenue saved, campaign cost, net benefit, ROI
- [ ] Changes committed with conventional commit messages (`feat:`, `fix:`, `docs:`)