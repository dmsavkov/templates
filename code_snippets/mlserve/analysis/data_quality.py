"""
Lightweight data-quality helpers:
- missingness_profile: quick per-column missing stats + simple drift signal between missing/not-missing groups
- plot_missing_rates: barplot of missing rates
- iqr_analysis: unchanged outlier helper
"""

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

def missingness_profile(df: pd.DataFrame, max_samples: int = 20_000) -> pd.DataFrame:
    """Compute basic missingness stats per column and a simple KS-based signal for numerics."""
    if len(df) > max_samples:
        df = df.sample(max_samples, random_state=42)

    rows = []
    for col in df.columns:
        na_mask = df[col].isna()
        na_rate = na_mask.mean()
        if na_rate == 0:
            continue

        row = {
            "feature": col,
            "missing_rate": na_rate,
            "n_missing": int(na_mask.sum()),
            "n_non_missing": int((~na_mask).sum()),
            "dtype": str(df[col].dtype),
        }

        # For numeric columns, compare distributions of missing vs non-missing rows (KS test)
        if pd.api.types.is_numeric_dtype(df[col]):
            non_na = df.loc[~na_mask, col].astype(float)
            na_side = df.loc[na_mask, col].astype(float)
            if len(non_na) > 5 and len(na_side) > 5:
                ks_stat, ks_p = stats.ks_2samp(non_na, na_side)
                row["ks_stat"] = ks_stat
                row["ks_pvalue"] = ks_p
            else:
                row["ks_stat"] = np.nan
                row["ks_pvalue"] = np.nan
        else:
            row["ks_stat"] = np.nan
            row["ks_pvalue"] = np.nan

        rows.append(row)

    return pd.DataFrame(rows).sort_values("missing_rate", ascending=False).reset_index(drop=True)


def plot_missing_rates(df: pd.DataFrame, top_n: int = 30):
    prof = missingness_profile(df)
    subset = prof.head(top_n)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=subset, x="missing_rate", y="feature", color="steelblue")
    plt.title(f"Missing rates (top {top_n})")
    plt.xlabel("Missing rate")
    plt.ylabel("")
    plt.tight_layout()
    plt.show()


def iqr_analysis(series: pd.Series):
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    outliers = series[(series < lower_bound) | (series > upper_bound)]
    return {
        "Q1": q1,
        "Q3": q3,
        "IQR": iqr,
        "Lower Bound": lower_bound,
        "Upper Bound": upper_bound,
        "Outliers": outliers,
        "Num Outliers": len(outliers),
    }