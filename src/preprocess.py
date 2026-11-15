"""
Scaling and feature selection.

"""

from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import MinMaxScaler


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "splits"
OUTPUT_DIR = ROOT_DIR / "data" / "normalized"

SEEDS = [42, 123, 456]

# Constant features identified in the paper
CONSTANT_FEATURES = [
    "P202",
    "P301",
    "P401",
    "P404",
    "P502",
    "P601",
    "P603"
]

DATASETS = [
    "train",
    "train_normal",
    "train_attack",
    "validation",
    "test"
]


def preprocess(seed):

    print(f"\n========== SEED {seed} ==========")

    input_dir = DATA_DIR / f"seed_{seed}"
    output_dir = OUTPUT_DIR / f"seed_{seed}"

    output_dir.mkdir(parents=True, exist_ok=True)

    # Load full training partition
    train = pd.read_parquet(input_dir / "train.parquet")

    # Identify the 44 model features
    feature_cols = train.drop(
        columns=["timestamp", "label"] + CONSTANT_FEATURES
    ).columns.tolist()

    if len(feature_cols) != 44:
        raise ValueError("Expected 44 model features")

    print("Original features:", train.shape[1] - 2)
    print("Removed constant features:", CONSTANT_FEATURES)
    print("Retained features:", len(feature_cols))

    # Fit scaler using training data only
    scaler = MinMaxScaler()

    scaler.fit(train[feature_cols])

    print("Scaler fitted on training data")

    # Apply the same scaler to each dataset
    for name in DATASETS:

        df = pd.read_parquet(input_dir / f"{name}.parquet")

        # Select and normalize features
        X = df[feature_cols]

        X_scaled = scaler.transform(X)

        # Convert normalized array into a DataFrame
        result = pd.DataFrame(
            X_scaled,
            columns=feature_cols,
            index=df.index
        )

        # Preserve binary labels
        result["label"] = df["label"].astype("int8")

        # Validate normalized data
        if not np.isfinite(X_scaled).all():
            raise ValueError(
                f"Invalid normalized values in {name}"
            )

        # Save normalized dataset
        output_file = output_dir / f"{name}.parquet"

        result.to_parquet(output_file, index=True)

        print(f"\n{name}:")
        print("Shape:", result.shape)
        print("Features:", len(feature_cols))
        print("Minimum:", X_scaled.min())
        print("Maximum:", X_scaled.max())
        print("Label counts:", result["label"].value_counts().to_dict())
        print("Saved:", output_file)

    # Save fitted scaler for reproducibility
    joblib.dump(
        scaler,
        output_dir / "scaler.joblib"
    )

    print("\nScaler saved")


def main():

    print("Starting SWaT normalization...", flush=True)

    for seed in SEEDS:
        preprocess(seed)

    print("\nAll preprocessing complete!")


if __name__ == "__main__":
    main()
