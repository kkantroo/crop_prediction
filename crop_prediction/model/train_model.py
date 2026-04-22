"""
model/train_model.py
--------------------
Step 1: Load and clean the Crop Recommendation dataset.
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


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    df = load_dataset(DATASET_PATH)
    inspect_dataset(df)
    df = clean_dataset(df)


if __name__ == '__main__':
    main()
