"""
feature_engineering.py
-----------------------
Reads the cleaned dataset (train_cleaned.csv) and produces a
fully-engineered feature set saved to data/train_engineered.csv.

Usage:
    python scripts/feature_engineering.py

Features created:
    FamilySize       – SibSp + Parch + 1
    IsAlone          – 1 if travelling solo, else 0
    Title            – extracted and consolidated from Name
    Deck             – first letter of Cabin (or 'Unknown')
    AgeGroup         – Child / Teen / Adult / Senior bins
    FarePerPerson    – Fare divided by FamilySize
    Fare_log         – log(Fare + 1) for skew reduction
    FarePerPerson_log– log(FarePerPerson + 1)
    Pclass_x_Sex     – interaction term: Pclass × Sex_female
    Age_x_Pclass     – interaction term: Age × Pclass
    One-hot dummies  – for Sex, Embarked, Title, Deck, AgeGroup
    Scaled versions  – StandardScaler applied to continuous features
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INPUT_CSV   = os.path.join(BASE_DIR, "data", "train_cleaned.csv")
OUTPUT_CSV  = os.path.join(BASE_DIR, "data", "train_engineered.csv")

# Title consolidation map
TITLE_MAP = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Mlle": "Miss", "Mme": "Mrs", "Ms": "Miss",
    "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare",
    "Lady": "Rare", "Sir": "Rare", "Capt": "Rare",
    "Don": "Rare", "Dona": "Rare", "Jonkheer": "Rare", "Countess": "Rare",
}


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[load] {len(df):,} rows loaded from '{path}'")
    return df


# ── Derived features ──────────────────────────────────────────────────────────

def add_family_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    FamilySize: total people in the passenger's group on board.
    IsAlone: 1 if travelling alone, 0 otherwise.

    Rationale: Research shows a non-linear group-size effect — small families
    survived better than solo travellers and very large families.
    """
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"]    = (df["FamilySize"] == 1).astype(int)
    print("[features] FamilySize and IsAlone created.")
    return df


def extract_title(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract the passenger's social title from the Name field.
    Rare/foreign titles are consolidated into 'Rare' to avoid
    sparse categories that provide no reliable signal.

    Rationale: Title is a compact proxy for gender, age, and social class —
    three variables that separately and jointly affected survival chances.
    """
    df["Title"] = df["Name"].str.extract(r",\s*([A-Za-z]+)\.", expand=False)
    df["Title"] = df["Title"].map(TITLE_MAP).fillna("Rare")
    print(f"[features] Title extracted. Distribution:\n{df['Title'].value_counts().to_string()}")
    return df


def extract_deck(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract the deck letter from the Cabin column.
    Missing cabins are labelled 'Unknown' — missingness itself is informative
    (third-class passengers rarely had recorded cabin assignments).

    Rationale: Deck position correlated with proximity to lifeboats.
    Upper decks (A, B, C) were first class and closest to the boat deck.
    """
    df["Deck"] = df["Cabin"].str[0].fillna("Unknown")
    df.drop(columns=["Cabin"], inplace=True, errors="ignore")
    print(f"[features] Deck extracted. Distribution:\n{df['Deck'].value_counts().to_string()}")
    return df


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bin Age into four categories.
    Bins: Child (0–11), Teen (12–17), Adult (18–59), Senior (60+).

    Rationale: The survival effect of age is not linear. Children were
    prioritised; seniors faced the worst odds. Discretising lets models
    capture this non-linear pattern without polynomial terms.
    """
    bins   = [0, 12, 18, 60, 100]
    labels = ["Child", "Teen", "Adult", "Senior"]
    df["AgeGroup"] = pd.cut(df["Age"], bins=bins, labels=labels, right=False)
    print("[features] AgeGroup created.")
    return df


def add_fare_per_person(df: pd.DataFrame) -> pd.DataFrame:
    """
    Divide the ticket fare by FamilySize to get an individual-level fare.

    Rationale: The raw Fare is often a group ticket price. Dividing by family
    size gives a better approximation of each passenger's actual spend and
    therefore their economic status.
    """
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"].clip(lower=1)
    print("[features] FarePerPerson created.")
    return df


# ── Encoding ──────────────────────────────────────────────────────────────────

def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """
    One-hot encode nominal categorical columns.
    Pclass is left as an integer (ordinal 1 > 2 > 3).

    Rationale: Nominal columns have no meaningful order — encoding them as
    integers would mislead linear and distance-based models into inferring a
    false ranking. One-hot encoding avoids this.
    """
    nominal_cols = ["Sex", "Embarked", "Title", "Deck", "AgeGroup"]
    present_cols = [c for c in nominal_cols if c in df.columns]
    df = pd.get_dummies(df, columns=present_cols, drop_first=False)
    print(f"[encode] One-hot encoded: {present_cols}")
    return df


# ── Transformations ───────────────────────────────────────────────────────────

def log_transform(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log(x + 1) to right-skewed continuous features.

    Rationale: Fare is heavily right-skewed. Log transformation compresses
    the tail, making the feature more Gaussian — a property that benefits
    linear models and reduces the leverage of extreme values.
    """
    for col in ["Fare", "FarePerPerson"]:
        if col in df.columns:
            df[f"{col}_log"] = np.log1p(df[col])
    print("[transform] Log features created: Fare_log, FarePerPerson_log")
    return df


def scale_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardise continuous features to zero mean, unit variance.

    Rationale: Algorithms such as logistic regression, SVM, and KNN are
    sensitive to feature scale. Standardisation ensures all features contribute
    equally to distance and gradient computations.
    """
    scale_cols = [
        "Age", "Fare", "FarePerPerson", "FamilySize",
        "Fare_log", "FarePerPerson_log"
    ]
    present = [c for c in scale_cols if c in df.columns]
    scaler  = StandardScaler()
    scaled  = scaler.fit_transform(df[present])
    for i, col in enumerate(present):
        df[f"{col}_scaled"] = scaled[:, i]
    print(f"[scale] Standardised: {present}")
    return df


# ── Interaction features ──────────────────────────────────────────────────────

def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create interaction terms to capture joint effects.

    Pclass_x_Sex_female: first-class women survived at ~97%; the interaction
        helps linear models capture this multiplicative effect.
    Age_x_Pclass: young age mattered more in lower classes where
        child evacuation priority was less consistently applied.
    """
    sex_female_col = "Sex_female"
    if sex_female_col in df.columns:
        df["Pclass_x_Sex_female"] = df["Pclass"] * df[sex_female_col]
    df["Age_x_Pclass"] = df["Age"] * df["Pclass"]
    print("[interactions] Pclass_x_Sex_female and Age_x_Pclass created.")
    return df


# ── Drop admin columns ────────────────────────────────────────────────────────

def drop_admin_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove identifier columns that carry no predictive signal.
    These would cause a model to memorise IDs rather than learn patterns.
    """
    admin = ["PassengerId", "Name", "Ticket"]
    cols_to_drop = [c for c in admin if c in df.columns]
    df.drop(columns=cols_to_drop, inplace=True)
    print(f"[drop] Removed admin columns: {cols_to_drop}")
    return df


# ── Pipeline ──────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 55)
    print("  Titanic – Feature Engineering Pipeline")
    print("=" * 55)

    df = load_data(INPUT_CSV)

    df = add_family_features(df)
    df = extract_title(df)
    df = extract_deck(df)
    df = add_age_group(df)
    df = add_fare_per_person(df)
    df = encode_categoricals(df)
    df = log_transform(df)
    df = scale_features(df)
    df = add_interactions(df)
    df = drop_admin_columns(df)

    print(f"\n[summary] Final shape: {df.shape}")
    print(f"[summary] Features: {[c for c in df.columns if c != 'Survived']}")

    os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[save] Engineered dataset saved to '{OUTPUT_CSV}'")
    print("\n[done] Feature engineering complete.")


if __name__ == "__main__":
    main()
