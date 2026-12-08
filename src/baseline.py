"""
Problem:
Establish anomaly detection performance under clean training conditions.

Goal:
Evaluate PCA, Isolation Forest, OCSVM, and LOF before introducing
training data contamination.

Experiment process:
1. Load normalized training, validation, and test data.
2. Train each anomaly detection model on normal observations.
3. Determine the classification threshold using validation data.
4. Evaluate each model on the test dataset.
5. Calculate mean and standard deviation across random seeds.
"""

from pathlib import Path
from time import perf_counter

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


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "normalized"
OUTPUT_DIR = ROOT_DIR / "results" / "baseline"


# Experiment settings
SEEDS = [42, 123, 456]


# Load normalized training, validation, and test data
# for the specified random seed.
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

    # Verify that training contains only normal observations.
    assert train["label"].eq(0).all()

    # Separate features from classification labels.
    X_train = train.drop(columns=["label"]).to_numpy()

    X_val = validation.drop(columns=["label"]).to_numpy()
    y_val = validation["label"].to_numpy()

    X_test = test.drop(columns=["label"]).to_numpy()
    y_test = test["label"].to_numpy()

    # Verify that each dataset contains 44 input features.
    assert X_train.shape[1] == 44
    assert X_val.shape[1] == 44
    assert X_test.shape[1] == 44

    return X_train, X_val, y_val, X_test, y_test


# Train and evaluate one anomaly detection model
# under clean training conditions.
def run_baseline(name, seed, data):

    X_train, X_val, y_val, X_test, y_test = data

    print(f"\n========== {name} | SEED {seed} ==========")

    # Initialize the anomaly detection model.
    model = create_model(name, seed)

    # Select training observations for the model.
    X_fit = select_training_data(
        X_train,
        name,
        seed
    )

    print("Training shape:", X_fit.shape)

    # Train the model and record training time.
    print("Training model...", flush=True)

    start = perf_counter()

    model.fit(X_fit)

    training_time = perf_counter() - start

    print(f"Training time: {training_time:.2f} seconds")

    # Calculate anomaly scores for validation observations.
    print("Scoring validation data...", flush=True)

    val_scores = model.decision_function(X_val)

    # Determine the classification threshold.
    threshold = calibrate_threshold(
        y_val,
        val_scores
    )

    # Calculate anomaly scores for test observations.
    print("Scoring test data...", flush=True)

    test_scores = model.decision_function(X_test)

    # Evaluate model performance on the test dataset.
    metrics = evaluate_model(
        y_test,
        test_scores,
        threshold
    )

    # Record experiment settings and evaluation results.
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


# Run baseline experiments for all models and random seeds.
# Save individual results and calculate summary statistics.
def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    # Run experiments for each random seed.
    for seed in SEEDS:

        data = load_data(seed)

        # Evaluate each anomaly detection model.
        for name in MODEL_NAMES:

            output_file = (
                OUTPUT_DIR / f"{name}_seed_{seed}.csv"
            )

            # Load results if the experiment is already complete.
            if output_file.exists():

                print(
                    f"Skipping completed run: {name}, {seed}"
                )

                result = pd.read_csv(
                    output_file
                ).iloc[0].to_dict()

            else:

                # Run the baseline experiment.
                result = run_baseline(
                    name,
                    seed,
                    data
                )

                # Save individual experiment results.
                pd.DataFrame([result]).to_csv(
                    output_file,
                    index=False
                )

            results.append(result)

    # Combine all baseline experiment results.
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "baseline_results.csv",
        index=False
    )

    # Select metrics for the baseline summary.
    summary_metrics = [
        "precision",
        "recall",
        "f1",
        "fnr",
        "fpr",
        "roc_auc",
        "average_precision",
        "training_time"
    ]

    # Calculate mean and standard deviation across random seeds.
    summary = results_df.groupby("model")[
        summary_metrics
    ].agg(["mean", "std"])

    # Save baseline summary results.
    summary.to_csv(
        OUTPUT_DIR / "baseline_summary.csv"
    )

    print("\n========== BASELINE SUMMARY ==========")

    print(summary.round(4).to_string())

    print("\nAll baseline experiments complete!")


# Start the baseline experiments.
if __name__ == "__main__":
    main()