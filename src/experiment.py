"""
Training-time contamination experiments.

Evaluate anomaly detection performance under different
contamination methods and budgets.

Compare results across models and random seeds to determine
how training data contamination affects detection performance.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from baseline import load_data
from models import MODEL_NAMES, create_model, select_training_data
from evaluate import calibrate_threshold, evaluate_model
from contamination import METHODS, BUDGETS, contaminate


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "normalized"
OUTPUT_DIR = ROOT_DIR / "results" / "contamination"


# Experiment settings
SEEDS = [42, 123, 456]

# Settings for testing a single experiment.
# SEEDS = [42]
# MODEL_NAMES = ["LOF"]
# METHODS = ["random"]
# BUDGETS = [0.01]


# Train and evaluate a model using contaminated training data.
# Record detection performance and training time.
def run_experiment(name, seed, method, budget, data, X_attack):

    X_train, X_val, y_val, X_test, y_test = data

    print(f"\n========== {name} | SEED {seed} | {method} | {budget:.0%} ==========", flush=True)

    # Select the same normal training data used in baseline experiments.
    X_clean = select_training_data(X_train, name, seed)

    # Apply the selected contamination method.
    X_fit, k = contaminate(X_clean, X_attack, method, budget, seed)

    print("Clean training shape:", X_clean.shape)
    print("Contaminated training shape:", X_fit.shape)
    print("Manipulated observations:", k)

    # Verify the contaminated dataset.
    assert X_fit.shape[1] == 44
    assert np.isfinite(X_fit).all()

    # Verify the number of training observations.
    if method == "feature_noise":
        assert len(X_fit) == len(X_clean)

    else:
        assert len(X_fit) == len(X_clean) + k

    # Initialize the anomaly detection model.
    model = create_model(name, seed)

    # Train the model and record training time.
    print("Training model...", flush=True)

    start = perf_counter()
    model.fit(X_fit)
    training_time = perf_counter() - start

    # Calculate validation anomaly scores.
    print("Scoring validation data...", flush=True)

    val_scores = model.decision_function(X_val)

    # Determine the classification threshold.
    threshold = calibrate_threshold(y_val, val_scores)

    # Calculate test anomaly scores.
    print("Scoring test data...", flush=True)

    test_scores = model.decision_function(X_test)

    # Evaluate detection performance.
    metrics = evaluate_model(y_test, test_scores, threshold)

    # Record experiment settings and results.
    result = {
        "model": name,
        "seed": seed,
        "contamination_method": method,
        "contamination_budget": budget,
        "clean_training_samples": len(X_clean),
        "training_samples": len(X_fit),
        "contaminated_samples": k,
        "actual_contaminated_fraction": k / len(X_fit),
        "training_time": training_time,
        **metrics
    }

    print("\nResults:")

    for key, value in result.items():
        print(f"{key}: {value}")

    return result


# Run all contamination experiments and save individual results.
# Calculate mean and standard deviation across random seeds.
def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    # Run experiments for each random seed.
    for seed in SEEDS:

        # Load normalized training, validation, and test data.
        data = load_data(seed)

        # Load attack observations from the training partition.
        attack = pd.read_parquet(DATA_DIR / f"seed_{seed}" / "train_attack.parquet")

        # Verify that all observations are labeled as attacks.
        assert attack["label"].eq(1).all()

        # Remove labels from model input features.
        X_attack = attack.drop(columns=["label"]).to_numpy()

        assert X_attack.shape[1] == 44

        # Evaluate each anomaly detection model.
        for name in MODEL_NAMES:

            # Evaluate each contamination method.
            for method in METHODS:

                # Evaluate each contamination budget.
                for budget in BUDGETS:

                    percent = int(budget * 100)

                    filename = f"{name}_seed_{seed}_{method}_{percent}pct.csv"
                    output_file = OUTPUT_DIR / filename

                    # Load results if the experiment is already complete.
                    if output_file.exists():

                        print(f"Skipping: {output_file.name}")
                        result = pd.read_csv(output_file).iloc[0].to_dict()

                    else:

                        # Run the contamination experiment.
                        result = run_experiment(name, seed, method, budget, data, X_attack)

                        # Save individual experiment results.
                        pd.DataFrame([result]).to_csv(output_file, index=False)

                    results.append(result)

    # Combine all contamination experiment results.
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "contamination_results.csv", index=False)

    # Define the experiment settings used to group results.
    group_columns = [
        "model",
        "contamination_method",
        "contamination_budget"
    ]

    # Define the metrics included in the summary.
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
    summary = results_df.groupby(group_columns)[summary_metrics].agg(["mean", "std"])

    # Save summary results.
    summary.to_csv(OUTPUT_DIR / "contamination_summary.csv")

    print("\n========== CONTAMINATION SUMMARY ==========")
    print(summary.round(4).to_string())
    print("\nTotal experiments:", len(results))
    print("All contamination experiments complete!")


# Start the contamination experiments.
if __name__ == "__main__":
    main()