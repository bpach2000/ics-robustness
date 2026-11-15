"""
________Dataset partitioning________

Training: 70%
Validation: 15%
Testing: 15%
Splitting method: Stratified random split
Random seeds: 42, 123, 456
Input features: 44
Model fitting: Normal-only training data
Contamination source: Attack observations from training partition
Normalization: MinMax, fitted on training data only
Threshold calibration: Labeled validation data
Final evaluation: Held-out test data

"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Define project directories
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "data" / "splits"

INPUT_FILE = DATA_DIR / "swat_attack_cleaned.parquet"

SEEDS = [42, 123, 456]


def split_dataset(df, seed):

    print(f"\n========== SEED {seed} ==========")

    # Split into 70% training and 30% temporary data
    train, temp = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df["label"]
    )

    # Split temporary data into validation and testing
    val, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=seed,
        stratify=temp["label"]
    )

    # Separate normal and attack training observations
    train_normal = train[train["label"] == 0].copy()
    train_attack = train[train["label"] == 1].copy()

    # Verify no overlapping observations
    assert train.index.intersection(val.index).empty
    assert train.index.intersection(test.index).empty
    assert val.index.intersection(test.index).empty

    # Verify all observations are accounted for
    assert len(train) + len(val) + len(test) == len(df)

    # Verify training pools
    assert len(train_normal) + len(train_attack) == len(train)
    assert train_normal["label"].eq(0).all()
    assert train_attack["label"].eq(1).all()

    # Print dataset statistics
    datasets = {
        "train": train,
        "train_normal": train_normal,
        "train_attack": train_attack,
        "validation": val,
        "test": test
    }

    for name, dataset in datasets.items():

        print(f"\n{name}:")
        print("Rows:", len(dataset))
        print("Label counts:", dataset["label"].value_counts().to_dict())
        print("Attack ratio:", f"{dataset['label'].mean():.2%}")

    # Create output directory for current seed
    seed_dir = OUTPUT_DIR / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # Save datasets
    for name, dataset in datasets.items():

        output_file = seed_dir / f"{name}.parquet"

        dataset.to_parquet(output_file, index=True)

        print("Saved:", output_file)


def main():

    # Load cleaned dataset
    print("Loading cleaned SWaT dataset...", flush=True)

    df = pd.read_parquet(INPUT_FILE)

    print("Dataset shape:", df.shape)
    print("Label counts:", df["label"].value_counts().to_dict())

    # Generate a separate split for each random seed
    for seed in SEEDS:
        split_dataset(df, seed)

    print("\nAll dataset splits complete!")


if __name__ == "__main__":
    main()