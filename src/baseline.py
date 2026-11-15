"""
Train PCA, IForest, OCSVM and LOF

"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from models import (
    MODEL_NAMES,
    create_model,
    select_training_data
)

from evaluate import (
    calibrate_threshold,
    evaluate_model
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "normalized"
OUTPUT_DIR = ROOT_DIR / "results" / "baseline"

SEEDS = [42, 123, 456]


def load_data(seed):

    seed_dir = DATA_DIR / f"seed_{seed}"

    train = pd.read_parquet(
        seed_dir / "train_normal.parquet"
    )

    validation = pd.read_parquet(
        seed_dir / "validation.parquet"
    )

    test = pd.read_parquet(
        seed_dir / "test.parquet"
    )

    # Verify clean training data
    assert train["label"].eq(0).all()

    # Separate model features from labels
    X_train = train.drop(columns=["label"]).to_numpy()

    X_val = validation.drop(columns=["label"]).to_numpy()
    y_val = validation["label"].to_numpy()

    X_test = test.drop(columns=["label"]).to_numpy()
    y_test = test["label"].to_numpy()

    # Verify feature dimensions
    assert X_train.shape[1] == 44
    assert X_val.shape[1] == 44
    assert X_test.shape[1] == 44

    return X_train, X_val, y_val, X_test, y_test


def run_baseline(name, seed, data):

    X_train, X_val, y_val, X_test, y_test = data

    print(f"\n========== {name} | SEED {seed} ==========")

    # Initialize model
    model = create_model(name, seed)

    # Select training observations
    X_fit = select_training_data(
        X_train,
        name,
        seed
    )

    print("Training shape:", X_fit.shape)

    # Train model
    print("Training model...", flush=True)

    start = perf_counter()

    model.fit(X_fit)

    training_time = perf_counter() - start

    print(f"Training time: {training_time:.2f} seconds")

    # Calculate validation anomaly scores
    print("Scoring validation data...", flush=True)

    val_scores = model.decision_function(X_val)

    # Determine threshold using validation data only
    threshold = calibrate_threshold(
        y_val,
        val_scores
    )

    # Calculate test anomaly scores
    print("Scoring test data...", flush=True)

    test_scores = model.decision_function(X_test)

    # Evaluate held-out test data
    metrics = evaluate_model(
        y_test,
        test_scores,
        threshold
    )

    result = {
        "model": name,
        "seed": seed,
        "contamination_method": "clean",
        "contamination_budget": 0.0,
        "training_samples": len(X_fit),
        "training_time": training_time,
        **metrics
    }

    print("\nResults:")

    for key, value in result.items():

        print(f"{key}: {value}")

    return result


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    for seed in SEEDS:

        data = load_data(seed)

        for name in MODEL_NAMES:

            output_file = (
                OUTPUT_DIR / f"{name}_seed_{seed}.csv"
            )

            # Resume completed experiments
            if output_file.exists():

                print(
                    f"Skipping completed run: {name}, {seed}"
                )

                result = pd.read_csv(
                    output_file
                ).iloc[0].to_dict()

            else:

                result = run_baseline(
                    name,
                    seed,
                    data
                )

                # Save each individual experiment
                pd.DataFrame([result]).to_csv(
                    output_file,
                    index=False
                )

            results.append(result)

    # Save all experimental results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "baseline_results.csv",
        index=False
    )

    # Calculate mean and standard deviation
    summary = results_df.groupby("model")[
        [
            "precision",
            "recall",
            "f1",
            "fnr",
            "fpr",
            "roc_auc",
            "average_precision",
            "training_time"
        ]
    ].agg(["mean", "std"])

    summary.to_csv(
        OUTPUT_DIR / "baseline_summary.csv"
    )

    print("\n========== BASELINE SUMMARY ==========")

    print(summary.round(4).to_string())

    print("\nAll baseline experiments complete!")


if __name__ == "__main__":
    main()
