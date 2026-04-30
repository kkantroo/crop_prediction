"""
model/train_model.py
--------------------
Load, clean, engineer features, and encode categorical columns
for the Crop Recommendation dataset.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, label_binarize
import matplotlib.pyplot as plt
import seaborn as sns


# ── Constants ──────────────────────────────────────────────────────────────────

DATASET_PATH      = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'Crop_recommendation.csv')
MODEL_DIR         = os.path.dirname(__file__)                        # model/
SOIL_ENCODER_PATH = os.path.join(MODEL_DIR, 'soil_type_encoder.pkl')
CROP_ENCODER_PATH = os.path.join(MODEL_DIR, 'encoder.pkl')
SCALER_PATH       = os.path.join(MODEL_DIR, 'scaler.pkl')
MODEL_PATH        = os.path.join(MODEL_DIR, 'crop_model.pkl')
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, 'confusion_matrix.png')
ROC_CURVE_PATH    = os.path.join(MODEL_DIR, 'roc_curve.png')

FEATURES          = ['soil_type', 'temperature', 'humidity', 'rainfall', 'ph']
TARGET            = 'label'
TEST_SIZE         = 0.20
RANDOM_STATE      = 42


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
    """Print column names and first 5 rows of the processed dataset."""
    print("\n── Final Dataset Sample ───────────────────────────────────")
    print("  Columns:", list(df.columns))
    print()
    print(df.head().to_string(index=False))


# ── Encoding ───────────────────────────────────────────────────────────────────

def encode_soil_type(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """
    Encode the 'soil_type' column using LabelEncoder and save the encoder.

    Encoding map (alphabetical order by default):
      Clay -> 0  |  Loamy -> 1  |  Sandy -> 2

    Returns
    -------
    df           : DataFrame with 'soil_type' replaced by integer codes
    soil_encoder : Fitted LabelEncoder (also saved to model/soil_type_encoder.pkl)
    """
    print("\n── Encoding: soil_type ────────────────────────────────────")

    soil_encoder = LabelEncoder()
    df['soil_type'] = soil_encoder.fit_transform(df['soil_type'])

    mapping = dict(zip(soil_encoder.classes_, soil_encoder.transform(soil_encoder.classes_)))
    print(f"  [i] Encoding map: {mapping}")

    joblib.dump(soil_encoder, SOIL_ENCODER_PATH)
    print(f"  [✔] Encoder saved to: {os.path.basename(SOIL_ENCODER_PATH)}")

    return df, soil_encoder


def encode_crop_label(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder]:
    """
    Encode the 'label' (crop name) column using LabelEncoder and save the encoder.

    The 'label' column is the prediction target — encoding converts crop names
    (e.g. 'rice', 'maize') into integer class indices for model training.

    Returns
    -------
    df            : DataFrame with 'label' replaced by integer class indices
    crop_encoder  : Fitted LabelEncoder (also saved to model/crop_label_encoder.pkl)
    """
    print("\n── Encoding: label (crop) ─────────────────────────────────")

    crop_encoder = LabelEncoder()
    df['label'] = crop_encoder.fit_transform(df['label'])

    unique_crops = list(zip(crop_encoder.classes_, crop_encoder.transform(crop_encoder.classes_)))
    print(f"  [i] Unique crops ({len(crop_encoder.classes_)}):")
    for name, code in unique_crops:
        print(f"        {code:>2}  →  {name}")

    joblib.dump(crop_encoder, CROP_ENCODER_PATH)
    print(f"  [✔] Encoder saved to: {os.path.basename(CROP_ENCODER_PATH)}")

    return df, crop_encoder


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, LabelEncoder, LabelEncoder]:
    """
    Orchestrate all encoding steps.

    Returns
    -------
    df            : Fully encoded DataFrame
    soil_encoder  : Fitted encoder for soil_type
    crop_encoder  : Fitted encoder for label (crop)
    """
    df, soil_encoder = encode_soil_type(df)
    df, crop_encoder = encode_crop_label(df)
    print("\n[✔] Encoding complete.")
    return df, soil_encoder, crop_encoder


# ── Main ───────────────────────────────────────────────────────────────────────

# ── Feature Selection & Splitting ─────────────────────────────────────────────

def select_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """
    Select model input features (X) and the target column (y).

    Features : soil_type, temperature, humidity, rainfall, ph
    Target   : label (encoded crop class)

    Returns
    -------
    X : pd.DataFrame — feature matrix
    y : pd.Series   — target vector
    """
    print("\n── Feature Selection ──────────────────────────────────────")
    X = df[FEATURES]
    y = df[TARGET]
    print(f"  [✔] Features selected : {FEATURES}")
    print(f"  [✔] Target            : '{TARGET}'")
    print(f"  [i] X shape: {X.shape}  |  y shape: {y.shape}")
    return X, y


def split_data(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split features and target into training and test sets.

    Parameters
    ----------
    test_size    : fraction reserved for testing (default 0.20 → 20%)
    random_state : seed for reproducibility

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    print("\n── Train / Test Split ─────────────────────────────────────")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"  [i] Split ratio   : {int((1 - test_size) * 100)}% train / {int(test_size * 100)}% test")
    print(f"  [i] Random state  : {random_state}")
    print()
    print(f"  {'Set':<10} {'X shape':<18} {'y shape'}")
    print(f"  {'-'*40}")
    print(f"  {'Train':<10} {str(X_train.shape):<18} {str(y_train.shape)}")
    print(f"  {'Test':<10} {str(X_test.shape):<18} {str(y_test.shape)}")
    return X_train, X_test, y_train, y_test


# ── Main ───────────────────────────────────────────────────────────────────────

def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """
    Fit StandardScaler on training data only, then transform both splits.

    Fitting on training data only prevents data leakage — the scaler
    has no knowledge of test-set statistics during training.

    The fitted scaler is saved to model/scaler.pkl so identical
    transformations can be applied to new inputs at prediction time.

    Returns
    -------
    X_train_scaled : scaled training feature matrix
    X_test_scaled  : scaled test feature matrix
    scaler         : fitted StandardScaler instance
    """
    print("\n── Feature Scaling (StandardScaler) ───────────────────────")

    scaler = StandardScaler()

    # Fit ONLY on training data, then transform both sets
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    print(f"  [✔] Scaler fitted on training data only (shape: {X_train.shape})")
    print(f"  [✔] X_train scaled  →  shape: {X_train_scaled.shape}")
    print(f"  [✔] X_test  scaled  →  shape: {X_test_scaled.shape}")
    print(f"  [i] Feature means (train): { {col: round(m, 4) for col, m in zip(X_train.columns, scaler.mean_)} }")

    joblib.dump(scaler, SCALER_PATH)
    print(f"  [✔] Scaler saved to: {os.path.basename(SCALER_PATH)}")

    return X_train_scaled, X_test_scaled, scaler


def train_model(X_train: np.ndarray, y_train: pd.Series) -> RandomForestClassifier:
    """
    Train a Random Forest Classifier on the scaled training data.

    Returns
    -------
    model : Trained RandomForestClassifier instance
    """
    print("\n── Model Training ─────────────────────────────────────────")
    print("  [i] Training RandomForestClassifier (n_estimators=200)...")
    
    model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    model.fit(X_train, y_train)
    
    print("  [✔] Training complete.")
    
    # Save the trained model
    joblib.dump(model, MODEL_PATH)
    print(f"  [✔] Model saved to: {os.path.basename(MODEL_PATH)}")
    
    return model


def evaluate_model(model: RandomForestClassifier, X_test: np.ndarray, y_test: pd.Series, crop_encoder: LabelEncoder) -> None:
    """
    Predict on test data and print evaluation metrics, 
    and generate confusion matrix and ROC curves.
    """
    print("\n── Model Evaluation ───────────────────────────────────────")
    
    # Predict on test set
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    
    # Calculate accuracy
    acc = accuracy_score(y_test, y_pred)
    print(f"  [✔] Accuracy Score : {acc * 100:.2f}%\n")
    
    # Print classification report using actual crop names
    print("  [i] Classification Report:")
    report = classification_report(
        y_test, 
        y_pred, 
        target_names=crop_encoder.classes_
    )
    
    # Indent the report for clean formatting
    for line in report.split('\n'):
        print(f"      {line}")

    # Generate Confusion Matrix
    print("\n  [i] Generating Confusion Matrix...")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=crop_encoder.classes_, 
                yticklabels=crop_encoder.classes_)
    plt.title('Confusion Matrix')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH)
    plt.close()
    print(f"  [✔] Confusion Matrix saved to: {os.path.basename(CONFUSION_MATRIX_PATH)}")

    # Generate ROC Curve (Multi-class One-vs-Rest)
    print("  [i] Generating ROC Curve...")
    # Binarize the output
    n_classes = len(crop_encoder.classes_)
    y_test_binarized = label_binarize(y_test, classes=range(n_classes))
    
    plt.figure(figsize=(12, 10))
    
    # Plot ROC curve for each class
    for i in range(n_classes):
        fpr, tpr, _ = roc_curve(y_test_binarized[:, i], y_prob[:, i])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, lw=2, label=f'{crop_encoder.classes_[i]} (AUC = {roc_auc:.2f})')
        
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC) Curve - Multi-class')
    plt.legend(loc="lower right", fontsize='small', ncol=2)
    plt.tight_layout()
    plt.savefig(ROC_CURVE_PATH)
    plt.close()
    print(f"  [✔] ROC Curve saved to: {os.path.basename(ROC_CURVE_PATH)}")


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    df = load_dataset(DATASET_PATH)
    inspect_dataset(df)
    df = clean_dataset(df)
    df = engineer_features(df)
    df, soil_encoder, crop_encoder = encode_features(df)
    print_updated_sample(df)
    X, y = select_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)
    model = train_model(X_train_scaled, y_train)
    evaluate_model(model, X_test_scaled, y_test, crop_encoder)


if __name__ == '__main__':
    main()
