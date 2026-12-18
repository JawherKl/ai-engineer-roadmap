# Value Engineering Case — SaaS Churn & Revenue-at-Risk

## Business Context
A B2B SaaS company wants to know **how much revenue is at risk from churn**
and **whether a retention campaign for at-risk accounts pays for itself**.
This case uses only Month 1 skills: NumPy/Pandas, linear algebra, statistics.

## Value Hypothesis
Accounts with high support tickets and low recent usage churn at a higher rate.
If we target active at-risk accounts with a retention campaign, we can save a
measurable fraction of their MRR.

## Method (all from Month 1)
1. **Data generation / ingestion** — synthetic but realistic churn dataset (`data_generator.py`)
2. **Cleaning & profiling** — dedupe, median imputation, revenue feature (`eda_analysis.py`)
3. **Statistical evidence** — Welch t-test, chi-square, bootstrap CI
4. **Linear algebra tie-in** — OLS linear probability model via `np.linalg.lstsq`
5. **Value report** — segment size, churn rate CI, expected saved customers, MRR saved,
   campaign cost, net annual benefit, ROI (`value_report.py`)

## Run
```bash
python run_analysis.py
```
Outputs written to `outputs/`: `month1_value_report.json`, `clean_churn_data.csv`, `correlation_matrix.csv`.

## Success Criteria
- Report includes all financial fields and a 95% CI on segment churn rate
- Statistical tests support the segment definition (p < 0.05)
- ROI calculation is transparent and reproducible