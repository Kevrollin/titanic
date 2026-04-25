"""
data_cleaning.py
----------------
Cleans the raw Titanic training dataset and saves the result to
data/train_cleaned.csv.

Usage:
    python scripts/data_cleaning.py

Steps performed:
    1. Load raw train.csv
    2. Impute Age (median by Pclass × Sex)
    3. Impute Embarked (mode)
    4. Cap Fare outliers at the 99th percentile
    5. Drop duplicates (if any)
    6. Save cleaned dataset
"""

import os
import pandas as pd
import numpy as np


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CSV = os.path.join(BASE_DIR, "data", "train.csv")
OUTPUT_CSV = os.path.join(BASE_DIR, "data", "train_cleaned.csv")


def load_data(path: str) -> pd.DataFrame:
    """Load the raw CSV and return a DataFrame."""
    df = pd.read_csv(path)
    print(f"[load] Loaded {len(df):,} rows × {df.shape[1]} columns from '{path}'")
    return df


def report_missing(df: pd.DataFrame) -> None:
    """Print a summary of missing values."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("[missing] No missing values found.")
        return
    pcts = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({"count": missing, "pct": pcts})
    print("[missing] Columns with missing values:")
    print(report.to_string())


def impute_age(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute missing Age values using the median age for each
    (Pclass, Sex) group.

    Rationale: Age varies systematically by class and gender.
    A single global median would distort the within-group distributions.
    We use the median (not mean) because Age is slightly right-skewed.
    """
    medians = df.groupby(["Pclass", "Sex"])["Age"].median()
    mask = df["Age"].isnull()
    df.loc[mask, "Age"] = df[mask].apply(
        lambda row: medians.loc[row["Pclass"], row["Sex"]], axis=1
    )
    n_imputed = mask.sum()
    print(f"[age] Imputed {n_imputed} missing Age values (median by Pclass × Sex).")
    return df


def impute_embarked(df: pd.DataFrame) -> pd.DataFrame:
    """
    Impute the 2 missing Embarked values with the most common port.

    Rationale: Only 2 rows are affected; dropping them would be wasteful.
    Mode imputation is safe when missingness is this rare and likely random.
    """
    mode_port = df["Embarked"].mode()[0]
    n_missing = df["Embarked"].isnull().sum()
    df["Embarked"].fillna(mode_port, inplace=True)
    print(f"[embarked] Imputed {n_missing} missing values with mode = '{mode_port}'.")
    return df


def cap_fare_outliers(df: pd.DataFrame, percentile: float = 0.99) -> pd.DataFrame:
    """
    Cap the Fare column at the given percentile to reduce the influence
    of extreme outliers.

    Rationale: A handful of first-class fares (e.g., £512) are far above the
    bulk of the distribution. Capping—rather than dropping—preserves row count
    while preventing these values from distorting log transforms and scaled models.
    """
    cap = df["Fare"].quantile(percentile)
    n_capped = (df["Fare"] > cap).sum()
    df["Fare"] = df["Fare"].clip(upper=cap)
    print(f"[fare] Capped {n_capped} rows above £{cap:.2f} (p{int(percentile * 100)}).")
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate rows, if any exist."""
    n_dupes = df.duplicated().sum()
    if n_dupes:
        df = df.drop_duplicates()
        print(f"[dedup] Removed {n_dupes} duplicate rows.")
    else:
        print("[dedup] No duplicate rows found.")
    return df


def save_data(df: pd.DataFrame, path: str) -> None:
    """Save the cleaned DataFrame to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"[save] Cleaned dataset saved to '{path}'  ({len(df):,} rows).")


def main() -> None:
    print("=" * 55)
    print("  Titanic – Data Cleaning Pipeline")
    print("=" * 55)

    df = load_data(INPUT_CSV)
    report_missing(df)

    df = impute_age(df)
    df = impute_embarked(df)
    df = cap_fare_outliers(df)
    df = remove_duplicates(df)

    print("\n[verify] Missing values after cleaning:")
    remaining = df.isnull().sum()
    remaining = remaining[remaining > 0]
    if remaining.empty:
        print("  None — dataset is complete (excluding Cabin, handled in feature engineering).")
    else:
        print(remaining.to_string())

    save_data(df, OUTPUT_CSV)
    print("\n[done] Data cleaning complete.")


if __name__ == "__main__":
    main()
