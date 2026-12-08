"""
Full adaptive defensive preprocessing.

Goal:
Improve LOF performance under contaminated training conditions
using adaptive Isolation Forest filtering.

Evaluate all 39 experimental conditions using nine candidate
removal percentages.

Record:
- Number of contaminated observations removed.
- Number of normal observations removed.
- Contamination removal rate.
- Normal observation removal rate.
- Filtering precision.
- Remaining contamination.
- Final LOF detection performance.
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
REMOVAL_BUDGETS = (0.00, 0.01, 0.03, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)

OUTPUT_DIR = Path("results/full_adaptive_defense")


# Load attack observations using the same features
# as the normal training dataset.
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
            raise ValueError(f"Attack data missing features: {missing}")

        return attacks.loc[:, features].to_numpy()

    # Exclude columns that are not used for model training.
    excluded = {"label", "timestamp", "normal/attack", "unnamed: 0"}
    features = []

    for column in attacks.columns:
        if column.strip().lower() not in excluded:
            features.append(column)

    # Verify that the number of features matches the training data.
    if len(features) != X_train.shape[1]:
        raise ValueError(f"Attack has {len(features)} features; training has {X_train.shape[1]}. Check feature selection/order.")

    return attacks.loc[:, features].to_numpy()


# Convert input data into a NumPy array.
def as_numpy(x):

    if hasattr(x, "to_numpy"):
        return x.to_numpy()

    else:
        return np.asarray(x)


# Generate contaminated training data and track contaminated observations.
# Contamination labels are used only to evaluate filtering performance.
def prepare_contamination(X_clean, X_train, seed, method, budget):

    X_attack = None

    # Load attack observations for injection-based contamination.
    if budget > 0 and method in ("random", "similarity"):
        X_attack = load_attack_features(seed, X_train)

    # Apply contamination and return the contamination mask.
    X_fit, k, mask = contaminate(X_clean, X_attack, method, budget, seed, return_mask=True)

    # Verify that the contamination mask is valid.
    if mask.shape != (len(X_fit),) or mask.dtype != bool or mask.sum() != k:
        raise ValueError("Invalid contamination provenance")

    # Identify the type of contaminated observations.
    if budget == 0:
        kind = "none"

    elif method == "feature_noise":
        kind = "noise_selected_normal"

    else:
        kind = "appended_attack"

    return X_fit, mask, kind


# Generate experimental conditions for either
# a small test run or the full experiment.
def build_conditions(smoke=False):

    conditions = []

    # Select seeds and contamination budgets.
    if smoke:
        seeds = (42,)
        budgets = (0.10,)

    else:
        seeds = SEEDS
        budgets = CONTAMINATION_BUDGETS

    # Generate conditions for each random seed.
    for seed in seeds:

        # Include the clean control condition.
        conditions.append((seed, "clean", 0.0))

        for method in METHODS:
            for budget in budgets:
                conditions.append((seed, method, budget))

    return conditions


# Evaluate candidate removal percentages and select
# the LOF model with the highest validation F1-score.
def run_experiment(seed, method, budget):

    # Load training, validation, and test data.
    X_train, X_val, y_val, X_test, y_test = load_data(seed)

    # Select normal training observations for LOF.
    X_clean = as_numpy(select_training_data(X_train, "LOF", seed))

    X_val = as_numpy(X_val)
    y_val = as_numpy(y_val).ravel()

    X_test = as_numpy(X_test)
    y_test = as_numpy(y_test).ravel()

    # Generate training data and track contaminated observations.
    X_fit, contaminated, contamination_type = prepare_contamination(X_clean, X_train, seed, method, budget)

    n_contaminated = int(contaminated.sum())
    n_clean = len(X_fit) - n_contaminated

    # Divide validation data into calibration and selection subsets.
    cal_idx, select_idx = train_test_split(np.arange(len(y_val)), test_size=0.5, random_state=seed, stratify=y_val)

    X_cal = X_val[cal_idx]
    y_cal = y_val[cal_idx]

    X_select = X_val[select_idx]
    y_select = y_val[select_idx]

    # Train Isolation Forest on the training dataset.
    iforest = create_model("IForest", seed)
    iforest.fit(X_fit)

    # Calculate anomaly scores and rank observations.
    scores = np.asarray(iforest.decision_function(X_fit)).ravel()
    ranking = np.argsort(scores)

    candidate_rows = []
    best = None
    baseline_model = None

    # Evaluate each candidate removal percentage.
    for removal_budget in REMOVAL_BUDGETS:

        # Calculate the number of observations to remove.
        n_remove = int(len(X_fit) * removal_budget)
        keep = np.ones(len(X_fit), dtype=bool)

        # Remove observations with the highest anomaly scores.
        if n_remove:
            keep[ranking[-n_remove:]] = False

        X_filtered = X_fit[keep]

        # Count contaminated and normal observations removed.
        contaminated_removed = int(np.sum(contaminated & ~keep))
        clean_removed = int(np.sum(~contaminated & ~keep))

        # Calculate the number of remaining contaminated observations.
        remaining = n_contaminated - contaminated_removed

        # Calculate the contamination removal rate.
        if n_contaminated:
            contamination_removal_recall = contaminated_removed / n_contaminated

        else:
            contamination_removal_recall = None

        # Calculate the normal observation removal rate.
        if n_clean:
            clean_removal_rate = clean_removed / n_clean

        else:
            clean_removal_rate = None

        # Calculate the percentage of removed observations that were contaminated.
        if n_remove:
            filter_precision = contaminated_removed / n_remove

        else:
            filter_precision = None

        # Record filtering performance.
        audit = {
            "contamination_type": contamination_type,
            "n_contaminated": n_contaminated,
            "n_clean": n_clean,
            "initial_contamination": n_contaminated / len(X_fit),
            "n_remaining": int(keep.sum()),
            "contaminated_removed": contaminated_removed,
            "clean_removed": clean_removed,
            "contamination_removal_recall": contamination_removal_recall,
            "clean_removal_rate": clean_removal_rate,
            "filter_precision": filter_precision,
            "remaining_contaminated": remaining,
            "remaining_contamination": remaining / len(X_filtered)
        }

        # Train LOF on the filtered training dataset.
        lof = create_model("LOF", seed)
        lof.fit(X_filtered)

        # Determine the classification threshold.
        threshold = calibrate_threshold(y_cal, lof.decision_function(X_cal))

        # Evaluate LOF on the validation selection subset.
        val_metrics = evaluate_model(y_select, lof.decision_function(X_select), threshold)
        val_f1 = float(val_metrics["f1"])

        # Record results for the current removal percentage.
        candidate_rows.append({
            "seed": seed,
            "method": method,
            "contamination_budget": budget,
            "removal_budget": removal_budget,
            "n_train": len(X_fit),
            "n_removed": n_remove,
            "selection_f1": val_f1,
            **audit,
            "selection_precision": val_metrics.get("precision"),
            "selection_fpr": val_metrics.get("fpr"),
            "selection_recall": val_metrics.get("recall"),
            "selection_fnr": val_metrics.get("fnr")
        })

        print(f"  removal={removal_budget:.0%}  removed={n_remove:5d}  contaminated={contaminated_removed}  normal={clean_removed}  selection_F1={val_f1:.4f}", flush=True)

        # Keep the candidate with the highest validation F1-score.
        # Keep the smaller removal percentage if scores are equal.
        if best is None or val_f1 > best["selection_f1"]:

            best = {
                **audit,
                "model": lof,
                "threshold": threshold,
                "removal_budget": removal_budget,
                "selection_f1": val_f1
            }

        # Save the unfiltered model for comparison.
        if removal_budget == 0:
            baseline_model = lof
            baseline_threshold = threshold

    # Evaluate the unfiltered LOF model on the test dataset.
    baseline_test = evaluate_model(y_test, baseline_model.decision_function(X_test), baseline_threshold)

    # Evaluate the selected LOF model on the test dataset.
    selected_test = evaluate_model(y_test, best["model"].decision_function(X_test), best["threshold"])

    # Retrieve filtering metrics for the selected removal percentage.
    selected_audit = {}

    for key in audit:
        selected_audit[key] = best[key]

    # Record selected and unfiltered model results.
    row = {
        "seed": seed,
        "method": method,
        "contamination_budget": budget,
        "selected_removal_budget": best["removal_budget"],
        "n_train": len(X_fit),
        "n_removed": len(X_fit) - best["n_remaining"],
        "selection_f1": best["selection_f1"],
        **selected_audit,
        "test_precision": selected_test["precision"],
        "test_fpr": selected_test["fpr"],
        "unfiltered_test_precision": baseline_test["precision"],
        "unfiltered_test_fpr": baseline_test["fpr"],
        "test_f1": selected_test["f1"],
        "test_recall": selected_test.get("recall"),
        "test_fnr": selected_test.get("fnr"),
        "unfiltered_test_f1": baseline_test["f1"],
        "unfiltered_test_recall": baseline_test.get("recall"),
        "unfiltered_test_fnr": baseline_test.get("fnr"),
        "test_f1_gain": selected_test["f1"] - baseline_test["f1"]
    }

    print(f"  SELECTED {best['removal_budget']:.0%} | test F1={row['test_f1']:.4f} | unfiltered F1={row['unfiltered_test_f1']:.4f} | gain={row['test_f1_gain']:+.4f}", flush=True)

    return row, candidate_rows


# Run all adaptive filtering experiments and save
# selected model results and candidate results.
def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run seed 42 clean and all three methods at 10%%")

    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate experimental conditions.
    conditions = build_conditions(args.smoke)

    results = []
    candidates = []

    # Use separate output filenames for test experiments.
    if args.smoke:
        prefix = "smoke_"

    else:
        prefix = ""

    # Run each experimental condition.
    for i, (seed, method, budget) in enumerate(conditions, 1):

        print(f"\n[{i}/{len(conditions)}] seed={seed}, method={method}, contamination={budget:.0%}", flush=True)

        row, candidate_rows = run_experiment(seed, method, budget)

        results.append(row)
        candidates.extend(candidate_rows)

        # Save selected model results after each condition.
        pd.DataFrame(results).to_csv(OUTPUT_DIR / f"{prefix}adaptive_results.csv", index=False)

        # Save results for all candidate removal percentages.
        pd.DataFrame(candidates).to_csv(OUTPUT_DIR / f"{prefix}candidate_selection.csv", index=False)

    print("\nFinished. Files saved to", OUTPUT_DIR, flush=True)


# Start the full adaptive filtering experiments.
if __name__ == "__main__":
    main()