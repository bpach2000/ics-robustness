"""
Data cleaning

"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


# Define project directories
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "SWaT_Dataset_Attack_v0.xlsx"
OUTPUT_FILE = OUTPUT_DIR / "swat_attack_cleaned.parquet"


def main():

    # Load original dataset
    print("Loading SWaT dataset...", flush=True)

    df = pd.read_excel(
        INPUT_FILE,
        sheet_name="Combined Data",
        header=1
    )

    print("Raw shape:", df.shape)

    # Clean column names
    df.columns = df.columns.astype(str).str.strip()

    # Remove unnamed columns
    df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]

    # Check for duplicate column names
    if df.columns.duplicated().any():
        raise ValueError("Duplicate column names found")

    print("Columns:", df.columns.tolist())

    # Validate label column
    if "Normal/Attack" not in df.columns:
        raise ValueError("Missing expected label column")

    print("\nOriginal label counts:")
    print(df["Normal/Attack"].value_counts(dropna=False))

    # Correct label formatting
    raw_labels = (
        df["Normal/Attack"]
        .astype("string")
        .str.lower()
        .str.replace(r"\s+", "", regex=True)
    )

    # Explicit spelling corrections, if needed
    corrections = {
        "atack": "attack",
        "attak": "attack",
        "nomal": "normal"
    }

    raw_labels = raw_labels.replace(corrections)

    # Validate corrected labels
    valid_labels = raw_labels.isin(["normal", "attack"])

    if not valid_labels.all():
        raise ValueError(
            f"Unexpected labels: {raw_labels[~valid_labels].unique()}"
        )

    # Convert labels into binary values
    df["label"] = raw_labels.eq("attack").astype("int8")

    print("\nCorrected label counts:")
    print(raw_labels.value_counts())

    # Convert timestamp
    ts_cols = [c for c in df.columns if c.lower() == "timestamp"]

    if len(ts_cols) != 1:
        raise ValueError("Expected exactly one timestamp column")

    df["timestamp"] = pd.to_datetime(
        df[ts_cols[0]].astype(str).str.strip(),
        dayfirst=True,
        errors="coerce"
    )

    invalid = df["timestamp"].isna().sum()

    print("\nUnparsed timestamps:", invalid)

    if invalid > 0:
        raise ValueError("Invalid timestamps found")

    # Identify sensor and actuator features
    feature_cols = [
        c for c in df.columns
        if c not in ("Normal/Attack", "label", "timestamp")
        and c not in ts_cols
    ]

    # Convert features into numeric values
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

    # Validate numerical data
    missing = X.isna().sum()

    print("\nMissing numeric values:")
    print(missing[missing > 0].to_dict())

    if missing.any():
        raise ValueError("Missing or non-numeric sensor values found")

    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Infinite feature values found")

    # Identify constant features for analysis
    constant = X.columns[X.nunique(dropna=False) <= 1].tolist()

    print("\nConstant columns:", constant)
    print("Number of constant columns:", len(constant))
    print("Total retained features:", X.shape[1])

    # Preserve ALL features
    result = X.copy()

    # Add metadata and binary labels
    result.insert(0, "timestamp", df["timestamp"])
    result["label"] = df["label"]

    # Check dataset dimensions against paper
    print("\nReproduction checks:")

    if len(result) != 449919:
        print("WARNING: Row count differs from paper")

    if X.shape[1] != 51:
        print("WARNING: Original feature count differs")

    if X.shape[1] - len(constant) != 44:
        print("WARNING: Nonconstant feature count differs from paper")

    # Save cleaned dataset
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("\nSaving cleaned dataset...", flush=True)

    result.to_parquet(OUTPUT_FILE, index=False)

    # Final report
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

    print("\nPreprocessing complete!")


if __name__ == "__main__":
    main()
