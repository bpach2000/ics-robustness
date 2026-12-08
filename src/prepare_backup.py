"""
Data cleaning and preparation.

Clean the original SWaT dataset, standardize labels,
convert timestamps, and validate numerical features.

Preserve all sensor and actuator features before
dataset partitioning and normalization.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "SWaT_Dataset_Attack_v0.xlsx"
OUTPUT_FILE = OUTPUT_DIR / "swat_attack_cleaned.parquet"


# Clean and validate the original SWaT dataset.
# Save the cleaned dataset in Parquet format.
def main():

    # Load the original dataset.
    print("Loading SWaT dataset...", flush=True)

    df = pd.read_excel(INPUT_FILE, sheet_name="Combined Data", header=1)

    print("Raw shape:", df.shape)

    # Clean column names.
    df.columns = df.columns.astype(str).str.strip()

    # Remove unnamed columns.
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]

    # Check for duplicate column names.
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found")

    print("Columns:", df.columns.tolist())

    # Verify that the label column exists.
    if "Normal/Attack" not in df.columns:
        raise ValueError("Missing expected label column")

    print("\nOriginal label counts:")
    print(df["Normal/Attack"].value_counts(dropna=False))

    # Standardize label formatting.
    raw_labels = df["Normal/Attack"].astype("string").str.lower().str.replace(r"\s+", "", regex=True)

    # Correct label spelling errors.
    corrections = {
        "atack": "attack",
        "attak": "attack",
        "nomal": "normal"
    }

    raw_labels = raw_labels.replace(corrections)

    # Verify that all labels are normal or attack.
    valid_labels = raw_labels.isin(["normal", "attack"])

    if not valid_labels.all():
        raise ValueError(f"Unexpected labels: {raw_labels[~valid_labels].unique()}")

    # Convert normal labels to 0 and attack labels to 1.
    df["label"] = raw_labels.eq("attack").astype("int8")

    print("\nCorrected label counts:")
    print(raw_labels.value_counts())

    # Identify the timestamp column.
    ts_cols = []

    for column in df.columns:
        if column.lower() == "timestamp":
            ts_cols.append(column)

    if len(ts_cols) != 1:
        raise ValueError("Expected exactly one timestamp column")

    # Convert timestamps into datetime values.
    df["timestamp"] = pd.to_datetime(df[ts_cols[0]].astype(str).str.strip(), dayfirst=True, errors="coerce")

    # Check for invalid timestamps.
    invalid = df["timestamp"].isna().sum()

    print("\nUnparsed timestamps:", invalid)

    if invalid > 0:
        raise ValueError("Invalid timestamps found")

    # Identify sensor and actuator features.
    feature_cols = []

    for column in df.columns:
        if column not in ("Normal/Attack", "label", "timestamp") and column not in ts_cols:
            feature_cols.append(column)

    # Convert sensor and actuator features into numeric values.
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    # Check for missing or non-numeric values.
    missing = X.isna().sum()

    print("\nMissing numeric values:")
    print(missing[missing > 0].to_dict())

    if missing.any():
        raise ValueError("Missing or non-numeric sensor values found")

    # Check for infinite feature values.
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Infinite feature values found")

    # Identify constant features without removing them.
    constant = X.columns[X.nunique(dropna=False) <= 1].tolist()

    print("\nConstant columns:", constant)
    print("Number of constant columns:", len(constant))
    print("Total retained features:", X.shape[1])

    # Preserve all sensor and actuator features.
    result = X.copy()

    # Add timestamps and binary labels.
    result.insert(0, "timestamp", df["timestamp"])
    result["label"] = df["label"]

    # Compare dataset dimensions against expected values.
    print("\nReproduction checks:")

    if len(result) != 449919:
        print("WARNING: Row count differs from paper")

    if X.shape[1] != 51:
        print("WARNING: Original feature count differs")

    if X.shape[1] - len(constant) != 44:
        print("WARNING: Nonconstant feature count differs from paper")

    # Create the output directory.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save the cleaned dataset.
    print("\nSaving cleaned dataset...", flush=True)

    result.to_parquet(OUTPUT_FILE, index=False)

    # Print the data preparation summary.
    print("\n========== DATA PREPARATION SUMMARY ==========")

    print("Saved:", OUTPUT_FILE)
    print("Final shape:", result.shape)
    print("Rows:", len(result))
    print("Features:", X.shape[1])
    print("Constant features:", len(constant))
    print("Missing values:", result.isna().sum().sum())
    print("Label counts:", result["label"].value_counts().to_dict())
    print("Start time:", result["timestamp"].min())
    print("End time:", result["timestamp"].max())

    print("\nData preparation complete!")


# Start data preparation.
if __name__ == "__main__":
    main()