"""
Problem:
LOF performs well on clean training data but experiences
performance degradation when training data is contaminated.

Goal:
Improve LOF performance on contaminated training data using
adaptive Isolation Forest filtering.

Instead of removing a fixed percentage of suspicious observations,
evaluate multiple removal percentages and select the percentage
that achieves the highest validation F1-score.

Experiment process:
1. Generate contaminated training data.
2. Train Isolation Forest and assign anomaly scores.
3. Rank observations by anomaly score.
4. Remove a candidate percentage of observations.
5. Train and evaluate LOF.
6. Select the best removal percentage.
7. Evaluate the selected model on the test dataset.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from models import create_model, select_training_data
from contamination import contaminate
from baseline import load_data
from evaluate import calibrate_threshold, evaluate_model


# Experiment settings
SEEDS = (42, 123, 456)
METHODS = ("random", "similarity", "feature_noise")
CONTAMINATION_BUDGETS = (0.01, 0.03, 0.05, 0.10)
REMOVAL_BUDGETS = (0.00, 0.01, 0.03, 0.05)

OUTPUT_DIR = Path("results/adaptive_defense")


# Load attack observations using the same features as the training data.
def load_attack_features(seed, X_train):

    path = Path(f"data/normalized/seed_{seed}/train_attack.parquet")
    attacks = pd.read_parquet(path)

    if isinstance(X_train, pd.DataFrame):
        features = list(X_train.columns)
        missing = []

        for name in features:
            if name not in attacks.columns:
                missing.append(name)

        if missing:
            raise ValueError(
                f"Attack data missing features: {missing}"
            )

        return attacks.loc[:, features].to_numpy()

    # Exclude columns that are not used for model training.
    excluded = {
        "label",
        "timestamp",
        "normal/attack",
        "unnamed: 0"
    }

    features = []

    for column in attacks.columns:
        if column.strip().lower() not in excluded:
            features.append(column)

    # Verify that the number of features matches the training data.
    if len(features) != X_train.shape[1]:
        raise ValueError(
            f"Attack has {len(features)} features; training has "
            f"{X_train.shape[1]}. Check feature selection/order."
        )

    return attacks.loc[:, features].to_numpy()


# Convert input data into a NumPy array.
def as_numpy(x):

    if hasattr(x, "to_numpy"):
        return x.to_numpy()

    else:
        return np.asarray(x)


# Run adaptive filtering for one seed, contamination method,
# and contamination budget.
def run_experiment(seed, method, budget):

    # Load training, validation, and test data.
    X_train, X_val, y_val, X_test, y_test = load_data(seed)

    X_clean = as_numpy(
        select_training_data(X_train, "LOF", seed)
    )

    X_val = as_numpy(X_val)
    y_val = as_numpy(y_val).ravel()

    X_test = as_numpy(X_test)
    y_test = as_numpy(y_test).ravel()

    # Generate clean or contaminated training data.
    if budget == 0:
        X_fit = X_clean.copy()

    else:
        X_attack = load_attack_features(seed, X_train)

        X_fit, _ = contaminate(
            X_clean,
            X_attack,
            method,
            budget,
            seed
        )

        X_fit = as_numpy(X_fit)

    # Divide validation data into calibration and selection subsets.
    cal_idx, select_idx = train_test_split(
        np.arange(len(y_val)),
        test_size=0.5,
        random_state=seed,
        stratify=y_val
    )

    X_cal = X_val[cal_idx]
    y_cal = y_val[cal_idx]

    X_select = X_val[select_idx]
    y_select = y_val[select_idx]

    # Train Isolation Forest on the training dataset.
    iforest = create_model("IForest", seed)
    iforest.fit(X_fit)

    # Assign anomaly scores and rank observations.
    # Higher scores indicate more suspicious observations.
    scores = np.asarray(
        iforest.decision_function(X_fit)
    ).ravel()

    ranking = np.argsort(scores)

    candidate_rows = []
    best = None

    # Evaluate each candidate removal percentage.
    for removal_budget in REMOVAL_BUDGETS:

        # Calculate the number of observations to remove.
        n_remove = int(len(X_fit) * removal_budget)

        keep = np.ones(len(X_fit), dtype=bool)

        # Remove observations with the highest anomaly scores.
        if n_remove:
            keep[ranking[-n_remove:]] = False

        X_filtered = X_fit[keep]

        # Train LOF on the filtered training dataset.
        lof = create_model("LOF", seed)
        lof.fit(X_filtered)

        # Determine the classification threshold.
        threshold = calibrate_threshold(
            y_cal,
            lof.decision_function(X_cal)
        )

        # Evaluate LOF using the validation selection subset.
        val_metrics = evaluate_model(
            y_select,
            lof.decision_function(X_select),
            threshold
        )

        val_f1 = float(val_metrics["f1"])

        # Record the results for the current removal percentage.
        candidate_rows.append({
            "seed": seed,
            "method": method,
            "contamination_budget": budget,
            "removal_budget": removal_budget,
            "n_train": len(X_fit),
            "n_removed": n_remove,
            "selection_f1": val_f1,
            "selection_recall": val_metrics.get("recall"),
            "selection_fnr": val_metrics.get("fnr"),
        })

        print(
            f"  removal={removal_budget:.0%}  "
            f"removed={n_remove:5d}  "
            f"selection_F1={val_f1:.4f}",
            flush=True
        )

        # Keep the candidate with the highest validation F1.
        # If scores are equal, keep the smaller removal percentage.
        if best is None or val_f1 > best["selection_f1"]:
            best = {
                "model": lof,
                "threshold": threshold,
                "removal_budget": removal_budget,
                "selection_f1": val_f1,
            }

        # Evaluate the unfiltered LOF model for comparison.
        if removal_budget == 0:
            baseline_test = evaluate_model(
                y_test,
                lof.decision_function(X_test),
                threshold
            )

    # Evaluate the selected LOF model on the test dataset.
    selected_test = evaluate_model(
        y_test,
        best["model"].decision_function(X_test),
        best["threshold"]
    )

    # Record the selected model and unfiltered model results.
    row = {
        "seed": seed,
        "method": method,
        "contamination_budget": budget,
        "selected_removal_budget": best["removal_budget"],
        "selection_f1": best["selection_f1"],
        "test_f1": selected_test["f1"],
        "test_recall": selected_test.get("recall"),
        "test_fnr": selected_test.get("fnr"),
        "unfiltered_test_f1": baseline_test["f1"],
        "unfiltered_test_recall": baseline_test.get("recall"),
        "unfiltered_test_fnr": baseline_test.get("fnr"),
        "test_f1_gain": selected_test["f1"] - baseline_test["f1"],
    }

    print(
        f"  SELECTED {best['removal_budget']:.0%} | "
        f"test F1={row['test_f1']:.4f} | "
        f"unfiltered F1={row['unfiltered_test_f1']:.4f} | "
        f"gain={row['test_f1_gain']:+.4f}",
        flush=True
    )

    return row, candidate_rows


# Create the experimental conditions, run the experiments,
# and save the results to CSV files.
def main():

    # Allow a small test run before running all experiments.
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run only seed 42 clean and 1%% random injection"
    )

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    conditions = []

    # Create conditions for a small test run.
    if args.smoke:
        conditions.append((42, "clean", 0.0))
        conditions.append((42, "random", 0.01))

    else:

        # Create uncontaminated control conditions.
        for seed in SEEDS:
            conditions.append((seed, "clean", 0.0))

        # Create conditions for each contamination method and budget.
        for seed in SEEDS:
            for method in METHODS:
                for budget in CONTAMINATION_BUDGETS:
                    conditions.append((seed, method, budget))

    results = []
    candidates = []

    # Use separate output filenames for small test runs.
    if args.smoke:
        prefix = "smoke_"

    else:
        prefix = ""

    # Run each experimental condition.
    for i, (seed, method, budget) in enumerate(conditions, 1):

        print(
            f"\n[{i}/{len(conditions)}] "
            f"seed={seed}, "
            f"method={method}, "
            f"contamination={budget:.0%}",
            flush=True
        )

        row, candidate_rows = run_experiment(
            seed,
            method,
            budget
        )

        results.append(row)
        candidates.extend(candidate_rows)

        # Save selected model results after each experiment.
        pd.DataFrame(results).to_csv(
            OUTPUT_DIR / f"{prefix}adaptive_results.csv",
            index=False
        )

        # Save results for all candidate removal percentages.
        pd.DataFrame(candidates).to_csv(
            OUTPUT_DIR / f"{prefix}candidate_selection.csv",
            index=False
        )

    print(
        "\nFinished. Files saved to",
        OUTPUT_DIR,
        flush=True
    )


# Start the experiment when the script is executed.
if __name__ == "__main__":
    main()