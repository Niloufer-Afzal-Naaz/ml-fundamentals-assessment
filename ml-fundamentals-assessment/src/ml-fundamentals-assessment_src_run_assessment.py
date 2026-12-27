"""End-to-end data cleaning, EDA, statistical testing, and artifact generation."""

import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd

from fundamentals import run_hypothesis_tests, summarize_numeric, validate_dataframe

REQUIRED_COLS = [
    "customer_id",
    "tenure_months",
    "monthly_charges",
    "support_tickets",
    "usage_score",
    "plan_tier",
    "region",
    "churned",
]


def generate_synthetic_dataset(n: int = 1200, seed: int = 42) -> pd.DataFrame:
    """Generate a reproducible customer telemetry dataset with missingness & outliers."""
    rng = np.random.default_rng(seed)
    tenure_months = rng.integers(1, 73, size=n)
    monthly_charges = np.round(rng.normal(68.0, 22.0, size=n).clip(18.0, 160.0), 2)
    support_tickets = rng.poisson(lam=1.6, size=n)
    plan_tier = rng.choice(["Basic", "Standard", "Pro", "Enterprise"], size=n, p=[0.30, 0.35, 0.25, 0.10])
    region = rng.choice(["North", "South", "East", "West"], size=n, p=[0.25, 0.25, 0.25, 0.25])

    tier_boost = {"Basic": 0.0, "Standard": 12.0, "Pro": 25.0, "Enterprise": 42.0}
    usage_score = np.round(
        (35.0 + np.array([tier_boost[t] for t in plan_tier]) + 0.35 * tenure_months + rng.normal(0, 11.0, size=n)).clip(5.0, 140.0),
        2,
    )

    logit = -1.15 - 0.032 * tenure_months + 0.014 * monthly_charges + 0.38 * support_tickets - 0.015 * usage_score
    prob_churn = 1.0 / (1.0 + np.exp(-logit))
    churned = (rng.random(n) < prob_churn).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"CUST-{i:04d}" for i in range(1, n + 1)],
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "support_tickets": support_tickets,
        "usage_score": usage_score,
        "plan_tier": plan_tier,
        "region": region,
        "churned": churned,
    })

    df.loc[rng.choice(n, size=36, replace=False), "monthly_charges"] = np.nan
    df.loc[rng.choice(n, size=24, replace=False), "usage_score"] = np.nan
    df.loc[rng.choice(n, size=8, replace=False), "monthly_charges"] = rng.uniform(260.0, 340.0, size=8).round(2)
    return df


def clean_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing values by group/median and cap extreme IQR outliers."""
    validate_dataframe(raw_df, REQUIRED_COLS)
    df = raw_df.copy()

    tier_medians = df.groupby("plan_tier")["monthly_charges"].transform("median")
    df["monthly_charges"] = df["monthly_charges"].fillna(tier_medians).fillna(df["monthly_charges"].median())
    df["usage_score"] = df["usage_score"].fillna(df["usage_score"].median())

    q1, q3 = df["monthly_charges"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lower = max(0.0, float(q1 - 1.5 * iqr))
    upper = float(q3 + 1.5 * iqr)
    df["monthly_charges_capped"] = df["monthly_charges"].clip(lower, upper)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Data Science Fundamentals Assessment pipeline.")
    parser.add_argument("--input-csv", type=Path, default=Path("data/customer_telemetry_raw.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.input_csv.exists():
        raw_df = pd.read_csv(args.input_csv)
    else:
        raw_df = generate_synthetic_dataset()
        args.input_csv.parent.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(args.input_csv, index=False)

    clean_df = clean_dataset(raw_df)
    clean_df.to_csv(args.output_dir / "customer_telemetry_clean.csv", index=False)

    tests = run_hypothesis_tests(clean_df)
    churn_summary = summarize_numeric(clean_df["churned"]).__dict__
    report_metrics = {
        "row_count": int(len(clean_df)),
        "missing_values_after_cleaning": int(clean_df.isna().sum().sum()),
        "churn_summary": churn_summary,
        "hypothesis_tests": tests,
    }
    with open(args.output_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(report_metrics, f, indent=2)
    print(json.dumps(report_metrics, indent=2))


if __name__ == "__main__":
    main()
