# TEXAS-EMPLOYEE-SALARY-PREDICTION
# PRCP-1024: Texas State Employee Salary Prediction & Payroll Analysis

An end-to-end data science capstone project analyzing **149,481 employee payroll records** (**149,465 unique employees**) across all **113 Texas state government agencies** and **1,422 unique job titles** (**$7.581 Billion** annual payroll).

---

## Project Overview

This project addresses all requirements of **PRCP-1024-TexasSalaryPrediction** in a single, self-contained, fully executed Jupyter notebook alongside a serialized production model and a formatted executive PDF report:

- **Task 1 — Complete EDA Report:** Univariate, bivariate, agency, role, employment-class, tenure, and demographic compensation analysis with non-parametric hypothesis tests.
- **Task 2 — Predictive Modeling:** Leak-free machine learning pipelines predicting employee `ANNUAL` salary from legitimate pre-payroll HR and job-classification attributes.
- **Task 3a — Salary Outliers:** Multi-method outlier detection (IQR, Z-score, MAD Modified Z-score, and within-role IQR) profiling both executive high earners and low full-time stipend anomalies.
- **Task 3b — Manager vs. Employee Wage Disparities:** Full-time agency-level and within-family compensation ratios using a domain-refined manager classifier.
- **Task 3c — Changes Over Time:** Hire-cohort analysis across active headcount, salary progression/compression, total payroll, and hiring seasonality (explicitly documenting cross-sectional snapshot limits).
- **Model Comparison & Fairness Ablation:** Side-by-side comparison of 11 model configurations, 5-fold CV stability, and protected-attribute (`GENDER`, `ETHNICITY`) ablation.
- **Challenges Faced Report:** Quantitative audit of 11 data and modeling challenges, techniques applied, and rationale.

---

## Repository Contents

| File | Description | Size |
|------|-------------|------|
| `salary.ipynb` | Single self-contained, fully executed Jupyter notebook (41 cells, 0 errors, 14 embedded charts) | ~2.98 MB |
| `texas_salary_model.joblib` | Serialized demographic-free production pipeline (`HistGradientBoostingRegressor`) | 0.83 MB |
| `PRCP-1024-TexasSalaryPrediction_Report.pdf` | Formatted 14-page executive & technical PDF report | 2.43 MB |
| `salary.csv` | Raw Texas Tribune / Texas Comptroller state payroll dataset (149,481 rows × 21 cols) | ~44.65 MB |
| `read.md` | Project documentation (this file) | — |

---

## Dataset Summary & Data Cleaning

- **Source:** Texas Tribune / Texas Comptroller State Government Salary Database (mid-2020 snapshot, reference date `2020-07-01`).
- **Download Link:** https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/salary.zip
- **Key Quality Fixes & Leakage Prevention:**
  - Stripped trailing/leading whitespace across all text columns; collapsed double spaces in `CLASS TITLE`.
  - Converted **38,408** hidden whitespace-only `MI` strings to explicit `NaN`.
  - Fixed 2-digit year pivot bug (`12/01/68` parsed as `2068-12-01` → `1968-12-01`).
  - Corrected `STATUS` typo (`CTP - CLASSIFIED TEMPORARY FULL-TIME` → `CTF`) and decomposed into `EMP_CLASS`, `EMP_TENURE_TYPE`, and `WORK_SCHEDULE`.
  - Flagged **143 multi-job records** (32 sharing `STATE NUMBER`, representing 16 dual-job employees) via `IS_MULTI_JOB`.
  - **Removed target leakage:** `MONTHLY` (`max |ANNUAL − 12 × MONTHLY| = $5.82e-11`), `HRLY RATE` (`HRLY × HRS × 52` matches `ANNUAL` within `0.0077%` on all 1,748 hourly rows), and `summed_annual_salary`.
  - **Excluded PII & sparse metadata:** `LAST NAME`, `FIRST NAME`, `MI`, `STATE NUMBER`, `duplicated`, `multiple_full_time_jobs`, `combined_multiple_jobs`, `hide_from_search`, and redundant `AGENCY`.
  - **Refined Manager Detection (`IS_MANAGER`):** Identified **15,465** managers/executives (10.35%) while explicitly excluding **1,553 false positives** (`GAME WARDEN`, `CASE MGR`, `EXECUTIVE ASST`, `ADMINISTRATIVE ASST`, `JUDGE`, `JUSTICE`, `ATTORNEY`).

---

## Key Analytical Findings

### Task 1 — Exploratory Data Analysis
- **Compensation:** Mean **$50,714.21** vs. Median **$44,642.04** (skew = **2.70**; range **$600 – $553,500**); **98.27%** of records are full-time.
- **Concentration:** Top 5 agencies hold **72.5%** of headcount and **66.1%** of total payroll (led by HHSC: 36,667; TDCJ: 35,926).
- **Demographics (Unadjusted):** Male median **$45,000.00** vs. Female **$43,569.54** (`U = 3.15e9, p < 0.001`; narrows to **$1,044.84** for full-time only). Ethnicity differences are also significant (`Kruskal-Wallis H = 8,097.62, p < 0.001`).

### Task 3a — Salary Outliers
- **IQR (All Records, 1.5×IQR):** **9,031 outliers** (6.04%; 9,018 > `$91,617.18`, 13 < `$3,010.62`).
- **Z-Score (`|z| > 3`):** **2,617** (1.75%, all > `$126,066.23`).
- **Modified Z-Score (MAD, `|M| > 3.5`):** **6,806** (4.55%, all > `$98,715.87`).
- **Within-Role IQR (`n >= 30`):** **7,405** peer-group anomalies (5.18%), led by `CASE MGR III` (34.0%), `ADULT PROTECTIVE SVCS SPEC I` (33.9%), and `INVENTORY & STORE SPEC III` (33.6%).
- **Top Earners:** **378 employees > $200,000**, led by CPRIT Chief Scientific Officer (**$553,500**), TRS Chief Investment Officer (**$450,000**), and ERS Director of Investments (**$450,000**).
- **Low Full-Time Anomalies:** **708 full-time records < $20,000/yr**, predominantly legislative/elected-official stipends (`$2,400 – $7,200/yr`).

### Task 3b — Manager vs. Employee Wage Disparities (Full-Time)
- **Overall:** Managers/Executives median **$68,627** vs. Non-Managers **$43,647** (**1.57×**, +$24,981 gap).
- **Top Agencies (≥10 FT managers & ≥10 FT non-managers):** CPRIT (**2.72×**, +$115,065), Secretary of State (**2.30×**), Board of Public Accountancy (**2.29×**), Department of Banking (**2.08×**, +$85,050), and TxDOT (**2.08×**, +$52,044).
- **Within Role Families:** Widest in **Administrative & Clerical (2.42×)** and **Finance, Audit & Investments (1.86×)**; narrowest in **IT & Data Systems (1.08×)** and **Program, Policy & HR (1.13×)**.

### Task 3c — Changes Over Time (Hire Cohort Analysis)
> **Note:** Because `salary.csv` is a single mid-2020 snapshot (not a longitudinal panel), `EMPLOY DATE` analysis captures active hire-cohort tenure, hiring waves, and survivorship patterns rather than historical paychecks.
- **35.1%** of active staff were hired in **2018–mid-2020** vs. **818** retained pre-1990 hires (median **$81,006**).
- **`TROOPER`** shows strong step progression (**+36.4%**: `$53,242` in 2018–20 vs. `$79,323` in `<=1999`), while **`CHILD PROTECTIVE SVCS SPEC I` ($45,800)** and **`SGT OF CORREC OFFCRS` ($46,873)** show **0.00%** median growth across eras (flat pay bands).

---

## Model Comparison & Production Recommendation

All models were trained inside leak-free `sklearn.pipeline.Pipeline` / `ColumnTransformer` workflows with `TargetEncoder(cv=5, smooth='auto')` on high-cardinality categoricals (`AGENCY NAME`, `CLASS TITLE`, `CLASS CODE`) and an 80/20 split stratified by salary deciles (`119,584 train / 29,897 test`).

| Model | Test RMSE ($) | Test MAE ($) | MedAE ($) | MAPE (%) | Test R² |
|-------|-------------:|-------------:|----------:|---------:|--------:|
| Extra Trees (120 trees) | **$5,489.45** | $2,807.30 | $1,294.33 | 5.42% | **0.9505** |
| Random Forest (120 trees) | $5,547.02 | **$2,717.35** | **$1,178.41** | **5.22%** | 0.9495 |
| HistGradientBoosting (Tuned) | $5,619.25 | $2,896.64 | $1,461.15 | 5.62% | 0.9481 |
| **HGB Tuned (No Gender/Ethnicity) ★** | **$5,647.92** | **$2,885.87** | **$1,439.22** | **5.59%** | **0.9476** |
| HistGradientBoosting (Default) | $5,714.15 | $2,997.72 | $1,534.56 | 5.87% | 0.9464 |
| HistGradientBoosting (Log Target) | $5,776.27 | $2,935.65 | $1,465.26 | 5.50% | 0.9452 |
| Decision Tree (depth=14) | $6,139.78 | $2,995.87 | $1,330.44 | 5.70% | 0.9381 |
| Ridge Regression (L2) | $6,771.73 | $3,693.26 | $2,008.42 | 7.43% | 0.9247 |
| Linear Regression (OLS) | $6,913.77 | $3,744.73 | $2,020.93 | 7.62% | 0.9215 |
| ElasticNet (L1+L2) | $7,278.79 | $3,860.31 | $1,976.77 | 8.22% | 0.9130 |
| Dummy Regressor (Median) | $25,387.57 | $15,860.01 | $10,395.00 | 31.85% | -0.0588 |

**★ Recommended for Production:** `HistGradientBoostingRegressor (Tuned, No Gender/Ethnicity)` (`texas_salary_model.joblib`, **0.83 MB**).
- Strong 5-fold CV stability: **R² = 0.94 ± 0.01**, **RMSE = $6,046 ± $341**, **MAE = $2,958**.
- Removing `GENDER` and `ETHNICITY` *improved* MAE (−$10.77), MedAE (−$21.93), and MAPE (−0.03 pp) while eliminating protected-attribute bias.
- Compact **0.83 MB** serialized footprint ideal for containerized API deployment and annual retraining. *(Runner-up: demographic-free Extra Trees / Random Forest if raw error strictly outweighs artifact size.)*

---

## Tech Stack & Requirements

- Python 3.10+ (tested on **Python 3.14.6**)
- `pandas`, `numpy`, `scipy`
- `scikit-learn` (1.3+ required for `TargetEncoder`; tested on **1.9.0**)
- `matplotlib`, `seaborn`
- `joblib`, `nbformat`, `nbconvert`, `ipykernel`

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn joblib jupyter nbconvert
```

---

## How to Run

### 1. Re-run the Analysis & Training Notebook
```bash
jupyter notebook salary.ipynb
# or execute headlessly:
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=600 salary.ipynb
```

### 2. Predict Annual Salary with the Saved Production Model
```python
import joblib
import pandas as pd

model = joblib.load("texas_salary_model.joblib")

new_hire = pd.DataFrame([{
    "HRS PER WK": 40.0,
    "TENURE_YEARS": 0.0,
    "HIRE_YEAR": 2026,
    "HIRE_MONTH": 9,
    "IS_MANAGER": 0,
    "STATUS": "CRF - CLASSIFIED REGULAR FULL-TIME",
    "EMP_CLASS": "Classified",
    "EMP_TENURE_TYPE": "Regular",
    "WORK_SCHEDULE": "Full-Time",
    "ROLE_FAMILY": "Corrections & Detention",
    "CLASS_SERIES": "4",
    "AGENCY NAME": "TEXAS DEPARTMENT OF CRIMINAL JUSTICE",
    "CLASS TITLE": "CORREC OFFICER IV",
    "CLASS CODE": "4504",
}])

pred_annual = model.predict(new_hire)[0]
print(f"Estimated Annual Salary: ${pred_annual:,.2f} (${pred_annual / 12:,.2f}/month)")
```

---

## Notes & Governance

- Apply **human-in-the-loop review** for executive roles (`> $150k`, RMSE `$26k`) and part-time schedules (`MAPE 15.77%`).
- Retrain annually against fresh Texas Comptroller snapshots (aligned with the September 1 fiscal year) and archive snapshots to build a true longitudinal panel over time.
