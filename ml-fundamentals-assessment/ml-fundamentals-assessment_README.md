# Data Science Fundamentals Assessment

End-to-end submission for **Assignment 1: Data Science Fundamentals Assessment** (Machine Learning Engineer Internship).

## Project Overview
This project demonstrates core data science and machine learning engineering fundamentals using a reproducible synthetic customer telemetry dataset (`n = 1200` records, `8` columns) with injected missing values and extreme outliers. It covers data types, schema validation, group-aware imputation, IQR outlier capping, exploratory data analysis (EDA), parametric/non-parametric hypothesis testing, and bootstrap confidence intervals.

## Objectives
- Demonstrate mastery of Python data structures, `pandas`/`numpy` vectorization, and defensive schema validation.
- Apply statistical foundations (distributions, central tendency, spread, correlation, p-values, effect/test statistics, and bootstrap CIs).
- Follow industry best practices for reproducibility, documentation, and modular code organization.

## Technologies Used
- Python 3.x, NumPy, Pandas, SciPy, Matplotlib, Seaborn
- Jupyter Notebook, `python-docx`

## Installation Instructions
```bash
git clone <your-repo-url>
cd ml-fundamentals-assessment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to Run the Project
```bash
python src/run_assessment.py --input-csv data/customer_telemetry_raw.csv --output-dir outputs
```
Or open `notebooks/data_science_fundamentals.ipynb` in Jupyter.

## Methodology
1. **Schema & Data Type Validation**: Verify required columns and non-empty DataFrame prior to transformation.
2. **Missing Data & Outlier Handling**: Impute `monthly_charges` using within-`plan_tier` medians (fallback to global median), impute `usage_score` with global median, and cap `monthly_charges` outliers at `Q3 + 1.5 * IQR` (`124.08`).
3. **Statistical Inference**: Run Welch's two-sample t-test, Mann-Whitney U test, Pearson correlation, Spearman rank correlation, Chi-square test of independence, and 2,000-sample percentile bootstrap CI.

## Results (Observed on Current Run)
- **Overall Churn Rate**: `18.83%` (95% Bootstrap CI: `[16.75%, 21.17%]`)
- **Welch's t-test (Monthly Charges by Churn)**: `t = 2.5759`, `p = 1.040e-02`
- **Chi-square (Plan Tier vs. Churn)**: `chi2 = 2.0543`, `dof = 3`, `p = 5.612e-01`
- **Spearman (Support Tickets vs. Churn)**: `rho = 0.1399`, `p = 1.152e-06`

## Project Structure
```text
ml-fundamentals-assessment/
├── data/
│   └── customer_telemetry_raw.csv
├── docs/
├── notebooks/
│   └── data_science_fundamentals.ipynb
├── outputs/
│   ├── figures/
│   │   ├── fig1_distributions_cleaning.png
│   │   ├── fig2_churn_by_tier.png
│   │   └── fig3_correlation_heatmap.png
│   └── metrics_summary.json
├── src/
│   ├── fundamentals.py
│   └── run_assessment.py
├── README.md
└── requirements.txt
```

## References
- Pandas Documentation: https://pandas.pydata.org/docs/
- SciPy Stats Documentation: https://docs.scipy.org/doc/scipy/reference/stats.html
- NumPy Random Generator Guide: https://numpy.org/doc/stable/reference/random/index.html
