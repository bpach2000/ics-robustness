"""
Fixed-percentage defensive preprocessing.

Compare Isolation Forest filtering with random observation removal
to determine whether filtering improves LOF performance under
contaminated training conditions.

Limitation:
A fixed removal percentage may remove too many or too few
observations when the actual contamination level is unknown.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from baseline import load_data
from models import create_model, select_training_data
from contamination import contaminate
from evaluate import calibrate_threshold, evaluate_model


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "normalized"
OUTPUT_DIR = ROOT_DIR / "results" / "defense"


# Set to True to run a small test experiment.
SMOKE_TEST = False

if SMOKE_TEST:
    SEEDS = [42]
    METHODS = ["random"]
    BUDGETS = [0.01]
    REMOVAL_BUDGETS = [0.03]

else:
    SEEDS = [42, 123, 456]
    METHODS = ["random", "similarity", "feature_noise"]
    BUDGETS = [0.01, 0.03, 0.05, 0.10]
    REMOVAL_BUDGETS = [0.01, 0.03, 0.05]

DEFENSES = ["iforest", "random"]


# Load attack observations for the specified random seed.
def load_attack_data(seed):

    path = DATA_DIR / f"seed_{seed}" / "train_attack.parquet"
    df = pd.read_parquet(path)

    # Verify that all observations are labeled as attacks.
    assert df["label"].eq(1).all()

    return df.drop(columns=["label"]).to_numpy()


# Generate clean or contaminated training data.
# Track injected attack observations for filtering analysis.
def build_training_data(X_train, X_attack, method, budget, seed):

    # Select normal training observations for LOF.
    X_clean = select_training_data(X_train, "LOF", seed)

    if method == "clean":
        return X_clean.copy(), np.zeros(len(X_clean), dtype=bool)

    # Apply the selected contamination method.
    X_fit, k = contaminate(X_clean, X_attack, method, budget, seed)

    # Track injected attacks for experimental analysis only.
    # These labels are not provided to either model.
    if method in ["random", "similarity"]:

        injected_mask = np.zeros(len(X_fit), dtype=bool)
        injected_mask[len(X_clean):] = True

    else:

        # This experiment does not track feature-noise modifications.
        injected_mask = None

    return X_fit, injected_mask


# Use Isolation Forest to identify and remove observations
# with the highest anomaly scores.
def isolation_forest_filter(X_train, removal_budget, seed):

    n_samples = len(X_train)
    n_remove = int(removal_budget * n_samples)

    if n_remove == 0:
        return X_train.copy(), np.array([], dtype=int)

    # Train Isolation Forest on the training dataset.
    model = create_model("IForest", seed)
    model.fit(X_train)

    # Calculate anomaly scores.
    scores = model.decision_function(X_train)

    # Rank observations from least to most anomalous.
    ranked_indices = np.argsort(scores, kind="stable")

    # Select observations with the highest anomaly scores.
    removed_indices = ranked_indices[-n_remove:]

    # Remove selected observations.
    keep_mask = np.ones(n_samples, dtype=bool)
    keep_mask[removed_indices] = False

    X_filtered = X_train[keep_mask]

    return X_filtered, removed_indices


# Randomly remove observations as an experimental control.
def random_filter(X_train, removal_budget, seed):

    n_samples = len(X_train)
    n_remove = int(removal_budget * n_samples)

    rng = np.random.default_rng(seed + 10000)

    # Randomly select observations to remove.
    removed_indices = rng.choice(n_samples, size=n_remove, replace=False)

    # Remove selected observations.
    keep_mask = np.ones(n_samples, dtype=bool)
    keep_mask[removed_indices] = False

    X_filtered = X_train[keep_mask]

    return X_filtered, removed_indices


# Run one filtering experiment and evaluate LOF
# on the held-out test dataset.
def run_experiment(seed, method, budget, removal_budget, defense_name, data, X_attack):

    X_train, X_val, y_val, X_test, y_test = data

    print(f"\nLOF | Seed {seed} | {method} {budget:.0%} | {defense_name} filtering {removal_budget:.0%}", flush=True)

    # Generate the training dataset.
    X_fit, injected_mask = build_training_data(X_train, X_attack, method, budget, seed)

    print("Training samples before:", len(X_fit))

    # Apply the selected filtering method.
    start = perf_counter()

    if defense_name == "iforest":
        X_filtered, removed_indices = isolation_forest_filter(X_fit, removal_budget, seed)

    elif defense_name == "random":
        X_filtered, removed_indices = random_filter(X_fit, removal_budget, seed)

    else:
        raise ValueError("Unknown defense")

    filter_time = perf_counter() - start

    print("Training samples after:", len(X_filtered))
    print("Removed samples:", len(removed_indices))

    # Initialize filtering evaluation metrics.
    injected_removed = np.nan
    injection_removal_recall = np.nan
    clean_removed = np.nan

    # Calculate how many attack and normal observations were removed.
    if injected_mask is not None:

        injected_removed = int(injected_mask[removed_indices].sum())
        clean_removed = len(removed_indices) - injected_removed
        total_injected = int(injected_mask.sum())

        if total_injected > 0:
            injection_removal_recall = injected_removed / total_injected

        print("Injected attacks removed:", injected_removed)
        print("Normal observations removed:", clean_removed)

    # Initialize LOF.
    model = create_model("LOF", seed)

    # Train LOF on the filtered dataset.
    start = perf_counter()
    model.fit(X_filtered)
    training_time = perf_counter() - start

    # Calculate validation anomaly scores.
    val_scores = model.decision_function(X_val)

    # Determine the classification threshold.
    threshold = calibrate_threshold(y_val, val_scores)

    # Calculate test anomaly scores.
    test_scores = model.decision_function(X_test)

    # Evaluate detection performance.
    metrics = evaluate_model(y_test, test_scores, threshold)

    # Record experiment settings and results.
    result = {
        "model": "LOF",
        "seed": seed,
        "contamination_method": method,
        "contamination_budget": budget,
        "defense": defense_name,
        "removal_budget": removal_budget,
        "training_samples_before": len(X_fit),
        "training_samples_after": len(X_filtered),
        "removed_samples": len(removed_indices),
        "injected_removed": injected_removed,
        "clean_removed": clean_removed,
        "injection_removal_recall": injection_removal_recall,
        "filter_time": filter_time,
        "training_time": training_time,
        **metrics
    }

    print("\nResults:")
    print(f"F1: {result['f1']:.4f}")
    print(f"Precision: {result['precision']:.4f}")
    print(f"Recall: {result['recall']:.4f}")
    print(f"FNR: {result['fnr']:.4f}")
    print(f"FPR: {result['fpr']:.4f}")
    print(f"ROC-AUC: {result['roc_auc']:.4f}")

    return result


# Run all filtering experiments and save individual results.
# Calculate mean and standard deviation across random seeds.
def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    # Run experiments for each random seed.
    for seed in SEEDS:

        data = load_data(seed)
        X_attack = load_attack_data(seed)

        conditions = []

        # Include clean control conditions in the full experiment.
        if not SMOKE_TEST:
            conditions.append(("clean", 0.0))

        # Create contamination conditions.
        for method in METHODS:
            for budget in BUDGETS:
                conditions.append((method, budget))

        # Evaluate each contamination condition.
        for method, budget in conditions:

            # Evaluate each removal percentage.
            for removal_budget in REMOVAL_BUDGETS:

                # Compare Isolation Forest and random filtering.
                for defense_name in DEFENSES:

                    contamination_pct = round(budget * 100)
                    removal_pct = round(removal_budget * 100)

                    filename = f"LOF_seed_{seed}_{method}_{contamination_pct}pct_{defense_name}_remove_{removal_pct}pct.csv"
                    output_file = OUTPUT_DIR / filename

                    # Load results if the experiment is already complete.
                    if output_file.exists():

                        print("Skipping completed:", filename)
                        result = pd.read_csv(output_file).iloc[0].to_dict()

                    else:

                        # Run the filtering experiment.
                        result = run_experiment(seed, method, budget, removal_budget, defense_name, data, X_attack)

                        # Save individual experiment results.
                        pd.DataFrame([result]).to_csv(output_file, index=False)

                    results.append(result)

    # Combine all experiment results.
    results_df = pd.DataFrame(results)
    results_df.to_csv(OUTPUT_DIR / "defense_results.csv", index=False)

    # Define the experiment settings used to group results.
    group_columns = [
        "contamination_method",
        "contamination_budget",
        "defense",
        "removal_budget"
    ]

    # Define the metrics included in the summary.
    summary_metrics = [
        "f1",
        "fnr",
        "fpr",
        "roc_auc",
        "filter_time",
        "training_time"
    ]

    # Calculate mean and standard deviation across random seeds.
    summary = results_df.groupby(group_columns)[summary_metrics].agg(["mean", "std"])

    # Save summary results.
    summary.to_csv(OUTPUT_DIR / "defense_summary.csv")

    print("\n========== COMPLETE ==========")
    print("Total experiments:", len(results_df))
    print("Results saved:", OUTPUT_DIR)


# Start the filtering experiments.
if __name__ == "__main__":
    main()