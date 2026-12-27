"""Core Python & statistical fundamentals utilities for the assessment."""

from dataclasses import dataclass
from typing import Iterable, Tuple
import numpy as np
import pandas as pd
from scipy import stats


@dataclass(frozen=True)
class SummaryStats:
    """Container for central tendency, spread, and bootstrap CI."""
    count: int
    mean: float
    median: float
    std: float
    iqr: float
    ci_low: float
    ci_high: float


def validate_dataframe(df: pd.DataFrame, required_columns: Iterable[str]) -> None:
    """Raise ValueError if required columns are missing or DataFrame is empty."""
    if df.empty:
        raise ValueError("Input DataFrame is empty.")
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute non-parametric percentile bootstrap confidence interval for the mean."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("Cannot compute bootstrap CI on empty/all-NaN array.")
    rng = np.random.default_rng(seed)
    boot_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sample = rng.choice(arr, size=arr.size, replace=True)
        boot_means[i] = sample.mean()
    low, high = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(low), float(high)


def summarize_numeric(series: pd.Series, seed: int = 42) -> SummaryStats:
    """Return robust summary statistics for a numeric pandas Series."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    q25, q75 = np.percentile(s, [25, 75])
    ci_low, ci_high = bootstrap_mean_ci(s.to_numpy(), seed=seed)
    return SummaryStats(
        count=int(s.size),
        mean=float(s.mean()),
        median=float(s.median()),
        std=float(s.std(ddof=1)),
        iqr=float(q75 - q25),
        ci_low=ci_low,
        ci_high=ci_high,
    )


def run_hypothesis_tests(df: pd.DataFrame) -> dict:
    """Run Welch t-test, Mann-Whitney U, Chi-square, and correlation tests."""
    charges_churn = df.loc[df["churned"] == 1, "monthly_charges_capped"].dropna()
    charges_retain = df.loc[df["churned"] == 0, "monthly_charges_capped"].dropna()

    t_stat, t_p = stats.ttest_ind(charges_churn, charges_retain, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(charges_churn, charges_retain, alternative="two-sided")

    ct = pd.crosstab(df["plan_tier"], df["churned"])
    chi2, chi2_p, dof, _ = stats.chi2_contingency(ct)

    r_val, r_p = stats.pearsonr(df["tenure_months"], df["usage_score"])
    rho_val, rho_p = stats.spearmanr(df["support_tickets"], df["churned"])

    return {
        "welch_t_stat": float(t_stat),
        "welch_p_value": float(t_p),
        "mann_whitney_u_stat": float(u_stat),
        "mann_whitney_p_value": float(u_p),
        "chi2_stat": float(chi2),
        "chi2_dof": int(dof),
        "chi2_p_value": float(chi2_p),
        "pearson_tenure_usage_r": float(r_val),
        "pearson_tenure_usage_p_value": float(r_p),
        "spearman_tickets_churn_rho": float(rho_val),
        "spearman_tickets_churn_p_value": float(rho_p),
    }
