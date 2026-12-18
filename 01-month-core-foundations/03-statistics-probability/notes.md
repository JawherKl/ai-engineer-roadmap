# Statistics & Probability — Engineering Notes

## Why It Matters
AI engineering decisions are statistical claims: "model B is better", "this feature matters",
"this segment is at risk". Wrong statistics = wrong product decisions and wasted budget.

## Core Concepts
- **Descriptive stats**: mean, median, variance, quantiles, skew. Always visualize distributions.
- **CLT**: sample means → Normal as n grows; foundation for CIs and tests.
- **Confidence intervals**: uncertainty around estimates. Bootstrap CI is distribution-free.
- **Hypothesis testing**: H₀ vs H₁, p-value = P(data ≥ observed | H₀). p < α ⇒ reject H₀.
- **Type I / Type II errors**: false positive vs false negative; power = 1 − β.
- **Effect size**: statistical significance ≠ practical significance. Report magnitude.
- **Multiple comparisons**: Bonferroni / FDR when testing many features.

## Tests Cheat Sheet
| Scenario | Test |
| :--- | :--- |
| Two means, unequal variance | Welch t-test |
| Two proportions | Chi-square / z-test |
| Category × outcome independence | Chi-square contingency |
| Non-normal statistic (median, ratio) | Bootstrap CI |
| A/B sample size planning | Two-proportion power formula |

## Bootstrap Recipe
1. Resample with replacement `B` times (e.g., 2000).
2. Compute statistic on each sample.
3. Take `α/2` and `1−α/2` quantiles as CI.

## A/B Testing Rules
- Decide sample size **before** running (power ≥ 0.8, α = 0.05).
- One primary metric; guardrail metrics separately.
- Do not peek/stop early without sequential testing methods.
- Report CI and effect size, not just p-value.

## Practical Pitfalls
- Simpson's paradox (aggregate vs segment trends).
- Selection bias in "churned customers" cohorts.
- p-hacking via repeated tests on the same data.
- Treating correlated features as independent evidence.