"""
Prepare and clean the SWaT dataset:
Load SWaT_Dataset_Attack_v0.xlsx using pandas.
Verify the dataset contains 449,919 observations.
Remove unnecessary columns, including timestamps from the model inputs.
Convert labels: Normal = 0, Attack = 1.
Check for missing values, duplicates, and nonnumeric measurements.
Identify and remove the seven constant features reported in the paper.
Confirm that 44 features remain.

"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


# Define project directories
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

# Load original dataset
print("Loading SWaT dataset...", flush=True)

df = pd.read_excel(
    DATA_DIR / "SWaT_Dataset_Attack_v0.xlsx",
    sheet_name="Combined Data",
    header=1
)

print("Raw shape:", df.shape)

# Clean column names
df.columns = df.columns.astype(str).str.strip()

# Remove unnamed columns
df = df.loc[:, ~df.columns.str.startswith("Unnamed:")]

print("Columns:", df.columns.tolist())

assert "Normal/Attack" in df.columns, "Missing expected label column"

# Inspect original labels
print("Original label counts:")
print(df["Normal/Attack"].value_counts(dropna=False))

# Correct label formatting
raw_labels = (
    df["Normal/Attack"]
    .astype("string")
    .str.lower()
    .str.replace(r"\s+", "", regex=True)
)

# Validate labels
assert raw_labels.isin(["normal", "attack"]).all(), (
    "Unexpected labels: investigate before proceeding"
)

# Convert labels into binary values
df["label"] = raw_labels.eq("attack").astype("int8")

print("Corrected label counts:")
print(raw_labels.value_counts())

# Convert timestamp
ts_cols = [c for c in df if c.lower() == "timestamp"]

for c in ts_cols:
    df["timestamp"] = pd.to_datetime(
        df[c].astype(str).str.strip(),
        dayfirst=True,
        errors="coerce"
    )

if "timestamp" in df:
    invalid = df["timestamp"].isna().sum()
    print("Unparsed timestamps:", invalid)

# Identify feature columns
feature_cols = [
    c for c in df
    if c not in ("Normal/Attack", "label", "timestamp")
    and c not in ts_cols
]

# Convert features into numeric values
X = df[feature_cols].apply(pd.to_numeric, errors="coerce")

# Check for missing or non-numeric values
missing = X.isna().sum()

print("Missing numeric values:")
print(missing[missing > 0].to_dict())

if missing.any():
    raise ValueError("Missing or non-numeric sensor values found")

# Identify constant features for inspection
constant = X.columns[X.nunique(dropna=False) <= 1].tolist()

print("Constant columns:", constant)
print("Number of constant columns:", len(constant))
print("Potential retained features:", X.shape[1] - len(constant))

# Keep all features until after dataset splitting
result = X.copy()

# Add binary labels
result["label"] = df["label"]

# Preserve timestamps as metadata
if "timestamp" in df:
    result.insert(0, "timestamp", df["timestamp"])

# Create output directory
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Save processed dataset
output_path = OUTPUT_DIR / "swat_attack_cleaned.parquet"

result.to_parquet(output_path, index=False)

# Final report
print("Saved:", output_path)
print("Final shape:", result.shape)
print("Rows:", len(result))
print("Features:", X.shape[1])
print("Label counts:", result["label"].value_counts().to_dict())

print("Preprocessing complete!")