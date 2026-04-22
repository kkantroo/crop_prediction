"""
model/train_model.py
--------------------
Step 1: Load, clean, and engineer features for the Crop Recommendation dataset.
"""

import os
import pandas as pd


# ── Constants ──────────────────────────────────────────────────────────────────

DATASET_PATH = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'Crop_recommendation.csv')


# ── Data Loading ───────────────────────────────────────────────────────────────

def load_dataset(path: str) -> pd.DataFrame:
    """Load the CSV dataset from the given file path."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at: {os.path.abspath(path)}")
    df = pd.read_csv(path)
    print(f"[✔] Dataset loaded from: {os.path.abspath(path)}")
    return df


# ── Data Inspection ────────────────────────────────────────────────────────────

def inspect_dataset(df: pd.DataFrame) -> None:
    """Print shape, column names, and first 5 rows of the dataset."""
    print("\n── Dataset Shape ──────────────────────────────────────")
    print(f"  Rows: {df.shape[0]}, Columns: {df.shape[1]}")

    print("\n── Column Names ───────────────────────────────────────")
    for i, col in enumerate(df.columns, start=1):
        print(f"  {i:>2}. {col}")

    print("\n── First 5 Rows ───────────────────────────────────────")
    print(df.head().to_string(index=False))


# ── Data Cleaning ──────────────────────────────────────────────────────────────

def remove_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Check for and remove rows with missing values."""
    missing_count = df.isnull().sum().sum()

    print(f"\n── Missing Values ─────────────────────────────────────")
    if missing_count == 0:
        print("  [✔] No missing values found.")
    else:
        print(f"  [!] Found {missing_count} missing value(s). Removing affected rows...")
        df = df.dropna()
        print(f"  [✔] Rows after removal: {len(df)}")

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Check for and remove duplicate rows."""
    duplicate_count = df.duplicated().sum()

    print(f"\n── Duplicate Rows ─────────────────────────────────────")
    if duplicate_count == 0:
        print("  [✔] No duplicate rows found.")
    else:
        print(f"  [!] Found {duplicate_count} duplicate row(s). Removing...")
        df = df.drop_duplicates()
        print(f"  [✔] Rows after removal: {len(df)}")

    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Run all cleaning steps and return the cleaned DataFrame."""
    df = remove_missing_values(df)
    df = remove_duplicates(df)
    print(f"\n[✔] Cleaning complete. Final dataset shape: {df.shape}")
    return df


# ── Feature Engineering ────────────────────────────────────────────────────────

def classify_soil_type(n: float, p: float, k: float) -> str:
    """
    Classify soil type based on the average of N, P, and K nutrient levels.

    Thresholds:
      - Sandy : average NPK < 40
      - Loamy : average NPK between 40 and 60 (inclusive)
      - Clay  : average NPK > 60

    Parameters
    ----------
    n : float  — Nitrogen content
    p : float  — Phosphorus content
    k : float  — Potassium content

    Returns
    -------
    str — One of 'Sandy', 'Loamy', or 'Clay'
    """
    avg_npk = (n + p + k) / 3
    if avg_npk < 40:
        return 'Sandy'
    elif avg_npk <= 60:
        return 'Loamy'
    else:
        return 'Clay'


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature engineering steps:
      1. Add 'soil_type' column derived from N, P, K.
      2. Drop raw N, P, K columns.
    """
    print("\n── Feature Engineering ────────────────────────────────────")

    # Add soil_type column
    df['soil_type'] = df.apply(
        lambda row: classify_soil_type(row['N'], row['P'], row['K']),
        axis=1
    )
    print("  [✔] Added column: 'soil_type'")

    # Show distribution before dropping
    distribution = df['soil_type'].value_counts().to_dict()
    print(f"  [i] Soil type distribution: {distribution}")

    # Drop N, P, K
    df = df.drop(columns=['N', 'P', 'K'])
    print("  [✔] Removed columns: N, P, K")

    print(f"  [✔] Updated dataset shape: {df.shape}")
    return df


def print_updated_sample(df: pd.DataFrame) -> None:
    """Print column names and first 5 rows of the engineered dataset."""
    print("\n── Updated Dataset Sample ─────────────────────────────────")
    print("  Columns:", list(df.columns))
    print()
    print(df.head().to_string(index=False))


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    df = load_dataset(DATASET_PATH)
    inspect_dataset(df)
    df = clean_dataset(df)
    df = engineer_features(df)
    print_updated_sample(df)


if __name__ == '__main__':
    main()
