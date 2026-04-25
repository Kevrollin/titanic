"""
feature_selection.py
--------------------
Reads the engineered dataset and selects the best features for modelling.
Saves a lean, model-ready dataset to data/train_features.csv.

Usage:
    python scripts/feature_selection.py

Steps:
    1. Drop low-variance and admin columns
    2. Correlation analysis — flag highly redundant pairs
    3. Random Forest feature importance — rank all features
    4. Select features above importance threshold
    5. Save final feature set
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CSV   = os.path.join(BASE_DIR, "data", "train_engineered.csv")
OUTPUT_CSV  = os.path.join(BASE_DIR, "data", "train_features.csv")

# Threshold: features with Random Forest importance below this are dropped.
# 0.005 = 0.5% — anything contributing less is likely noise.
IMPORTANCE_THRESHOLD = 0.005

# Correlation threshold: flag pairs above this as potentially redundant.
CORR_THRESHOLD = 0.90


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Fill any remaining NaN (can arise in dummy columns after encoding)
    df = df.fillna(0)
    print(f"[load] {len(df):,} rows × {df.shape[1]} columns loaded from '{path}'")
    return df


def correlation_analysis(df: pd.DataFrame) -> None:
    """
    Identify pairs of highly correlated features and print a report.

    Rationale: Highly correlated features are largely redundant — they provide
    overlapping information. Keeping both can cause multicollinearity in linear
    models and slow down tree-based models without adding predictive value.
    """
    print(f"\n[correlation] Checking pairs with |r| > {CORR_THRESHOLD} ...")
    numeric_df = df.select_dtypes(include=[np.number]).drop(columns=["Survived"], errors="ignore")
    corr = numeric_df.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))

    high_corr = [
        (col, row, upper.loc[row, col])
        for col in upper.columns
        for row in upper.index
        if upper.loc[row, col] > CORR_THRESHOLD
    ]

    if high_corr:
        print(f"  Found {len(high_corr)} highly correlated pair(s):")
        for feat_a, feat_b, r in sorted(high_corr, key=lambda x: -x[2]):
            print(f"    {feat_a:<40}  ↔  {feat_b:<40}  r = {r:.3f}")
        print("  → These will be handled during importance-based selection.")
    else:
        print(f"  No pairs above threshold — no automatic drops needed.")


def compute_rf_importance(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fit a Random Forest on all numeric features and return importance scores.

    Rationale: Random Forest importance (mean decrease in Gini impurity) is a
    fast, model-based ranking that naturally handles non-linear relationships
    and interactions. It is used here as the primary selection criterion.
    """
    X = df.drop(columns=["Survived"]).select_dtypes(include=[np.number])
    y = df["Survived"]

    print(f"\n[importance] Training Random Forest on {X.shape[1]} features ...")
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    rf.fit(X, y)

    importance_df = pd.DataFrame({
        "Feature":    X.columns,
        "Importance": rf.feature_importances_,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    return importance_df


def select_features(importance_df: pd.DataFrame, threshold: float) -> list:
    """
    Return the list of features whose importance exceeds the threshold.

    Rationale: Setting an explicit cut-off avoids selecting features that
    contribute negligible signal and could introduce noise or slow inference.
    """
    selected = importance_df[importance_df["Importance"] >= threshold]["Feature"].tolist()
    dropped  = importance_df[importance_df["Importance"] <  threshold]["Feature"].tolist()

    print(f"\n[selection] Importance threshold: {threshold}")
    print(f"[selection] Features SELECTED ({len(selected)}):")
    for feat in selected:
        imp = importance_df.loc[importance_df["Feature"] == feat, "Importance"].values[0]
        print(f"    {feat:<45}  {imp:.4f}")

    print(f"\n[selection] Features DROPPED ({len(dropped)}) — below threshold:")
    for feat in dropped:
        imp = importance_df.loc[importance_df["Feature"] == feat, "Importance"].values[0]
        print(f"    {feat:<45}  {imp:.4f}")

    return selected


def save_final(df: pd.DataFrame, selected: list, path: str) -> None:
    """Save the final model-ready dataset."""
    keep = ["Survived"] + [f for f in selected if f in df.columns]
    df_final = df[keep]
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df_final.to_csv(path, index=False)
    print(f"\n[save] Final feature set ({df_final.shape[0]:,} rows × {df_final.shape[1]} cols) saved to '{path}'")


def main() -> None:
    print("=" * 55)
    print("  Titanic – Feature Selection Pipeline")
    print("=" * 55)

    df = load_data(INPUT_CSV)

    # Step 1: Correlation analysis (informational — no automatic drops)
    correlation_analysis(df)

    # Step 2: Random Forest importance ranking
    importance_df = compute_rf_importance(df)

    print("\n[importance] Full ranking:")
    print(importance_df.to_string(index=False))

    # Step 3: Select features above threshold
    selected = select_features(importance_df, IMPORTANCE_THRESHOLD)

    # Step 4: Save final feature set
    save_final(df, selected, OUTPUT_CSV)

    print("\n[done] Feature selection complete.")
    print(f"        Selected features saved to: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
