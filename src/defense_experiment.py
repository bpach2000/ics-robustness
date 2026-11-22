
"""
Contaminated training data -> isolation forest (assign anomly score to each
observation) -> Remove a fixed percentage -> train LOF (evaluate attack detection)

Limitation:
Issue is using amount of known contamination data, in practice we don't know this.
"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from baseline import load_data
from models import create_model, select_training_data
from contamination import contaminate
from evaluate import calibrate_threshold, evaluate_model


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "normalized"
OUTPUT_DIR = ROOT_DIR / "results" / "defense"

# Start with one experiment to verify the implementation.
# Set SMOKE_TEST = False to run the full experiment.
# SMOKE_TEST = True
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


# ============================================================
# LOAD ATTACK DATA
# ============================================================

def load_attack_data(seed):

    path = (
        DATA_DIR
        / f"seed_{seed}"
        / "train_attack.parquet"
    )

    df = pd.read_parquet(path)

    assert df["label"].eq(1).all()

    return df.drop(columns=["label"]).to_numpy()


# ============================================================
# BUILD CONTAMINATED TRAINING DATA
# ============================================================

def build_training_data(
    X_train, X_attack, method, budget, seed
):

    # Match Version 1 LOF training selection
    X_clean = select_training_data(
        X_train, "LOF", seed
    )

    if method == "clean":
        return (
            X_clean.copy(),
            np.zeros(len(X_clean), dtype=bool)
        )

    X_fit, k = contaminate(
        X_clean,
        X_attack,
        method,
        budget,
        seed
    )

    # Labels used ONLY to evaluate filtering quality.
    # They are never given to Isolation Forest or LOF.
    if method in ["random", "similarity"]:

        injected_mask = np.zeros(
            len(X_fit), dtype=bool
        )

        injected_mask[len(X_clean):] = True

    else:
        # Modified indices are not returned by the
        # current feature_noise implementation.
        injected_mask = None

    return X_fit, injected_mask


# ============================================================
# ISOLATION FOREST FILTER
# ============================================================

def isolation_forest_filter(
    X_train, removal_budget, seed
):

    n_samples = len(X_train)
    n_remove = int(removal_budget * n_samples)

    if n_remove == 0:
        return (
            X_train.copy(),
            np.array([], dtype=int)
        )

    # Train Isolation Forest on contaminated data
    model = create_model("IForest", seed)
    model.fit(X_train)

    # Higher scores indicate more anomalous observations
    scores = model.decision_function(X_train)

    # Rank from least to most anomalous
    ranked_indices = np.argsort(
        scores, kind="stable"
    )

    # Select highest-scoring observations
    removed_indices = ranked_indices[-n_remove:]

    keep_mask = np.ones(
        n_samples, dtype=bool
    )

    keep_mask[removed_indices] = False

    X_filtered = X_train[keep_mask]

    return X_filtered, removed_indices


# ============================================================
# RANDOM FILTER CONTROL
# ============================================================

def random_filter(
    X_train, removal_budget, seed
):

    n_samples = len(X_train)
    n_remove = int(removal_budget * n_samples)

    rng = np.random.default_rng(seed + 10000)

    removed_indices = rng.choice(
        n_samples,
        size=n_remove,
        replace=False
    )

    keep_mask = np.ones(
        n_samples, dtype=bool
    )

    keep_mask[removed_indices] = False

    X_filtered = X_train[keep_mask]

    return X_filtered, removed_indices


# ============================================================
# RUN ONE DEFENSE EXPERIMENT
# ============================================================

def run_experiment(
    seed,
    method,
    budget,
    removal_budget,
    defense_name,
    data,
    X_attack
):

    X_train, X_val, y_val, X_test, y_test = data

    print(
        f"\nLOF | Seed {seed} | "
        f"{method} {budget:.0%} | "
        f"{defense_name} filtering "
        f"{removal_budget:.0%}",
        flush=True
    )

    # Generate contaminated data
    X_fit, injected_mask = build_training_data(
        X_train,
        X_attack,
        method,
        budget,
        seed
    )

    print("Training samples before:", len(X_fit))

    # --------------------------------------------------------
    # Filter training data
    # --------------------------------------------------------

    start = perf_counter()

    if defense_name == "iforest":

        X_filtered, removed_indices = (
            isolation_forest_filter(
                X_fit, removal_budget, seed
            )
        )

    elif defense_name == "random":

        X_filtered, removed_indices = (
            random_filter(
                X_fit, removal_budget, seed
            )
        )

    else:
        raise ValueError("Unknown defense")

    filter_time = perf_counter() - start

    print("Training samples after:", len(X_filtered))
    print("Removed samples:", len(removed_indices))

    # --------------------------------------------------------
    # Evaluate how many injected attacks were removed
    # --------------------------------------------------------

    injected_removed = np.nan
    injection_removal_recall = np.nan
    clean_removed = np.nan

    if injected_mask is not None:

        injected_removed = int(
            injected_mask[removed_indices].sum()
        )

        clean_removed = (
            len(removed_indices) - injected_removed
        )

        total_injected = int(injected_mask.sum())

        if total_injected > 0:
            injection_removal_recall = (
                injected_removed / total_injected
            )

        print(
            "Injected attacks removed:",
            injected_removed
        )

        print(
            "Normal observations removed:",
            clean_removed
        )

    # --------------------------------------------------------
    # Train LOF on filtered data
    # --------------------------------------------------------

    model = create_model("LOF", seed)

    start = perf_counter()
    model.fit(X_filtered)
    training_time = perf_counter() - start

    # --------------------------------------------------------
    # Calibrate threshold on validation data
    # --------------------------------------------------------

    val_scores = model.decision_function(X_val)

    threshold = calibrate_threshold(
        y_val, val_scores
    )

    # --------------------------------------------------------
    # Evaluate on held-out test data
    # --------------------------------------------------------

    test_scores = model.decision_function(X_test)

    metrics = evaluate_model(
        y_test,
        test_scores,
        threshold
    )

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


# ============================================================
# MAIN EXPERIMENT LOOP
# ============================================================

def main():

    OUTPUT_DIR.mkdir(
        parents=True, exist_ok=True
    )

    results = []

    for seed in SEEDS:

        data = load_data(seed)
        X_attack = load_attack_data(seed)

        # Smoke test excludes clean controls.
        # Full experiment includes them.
        conditions = []

        if not SMOKE_TEST:
            conditions.append(("clean", 0.0))

        for method in METHODS:
            for budget in BUDGETS:
                conditions.append((method, budget))

        for method, budget in conditions:

            for removal_budget in REMOVAL_BUDGETS:

                for defense_name in DEFENSES:

                    contamination_pct = round(
                        budget * 100
                    )

                    removal_pct = round(
                        removal_budget * 100
                    )

                    filename = (
                        f"LOF_seed_{seed}_"
                        f"{method}_{contamination_pct}pct_"
                        f"{defense_name}_"
                        f"remove_{removal_pct}pct.csv"
                    )

                    output_file = OUTPUT_DIR / filename

                    # Resume without repeating completed runs
                    if output_file.exists():

                        print(
                            "Skipping completed:",
                            filename
                        )

                        result = pd.read_csv(
                            output_file
                        ).iloc[0].to_dict()

                    else:

                        result = run_experiment(
                            seed,
                            method,
                            budget,
                            removal_budget,
                            defense_name,
                            data,
                            X_attack
                        )

                        pd.DataFrame([result]).to_csv(
                            output_file,
                            index=False
                        )

                    results.append(result)

    # --------------------------------------------------------
    # Save combined results
    # --------------------------------------------------------

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "defense_results.csv",
        index=False
    )

    summary = results_df.groupby(
        [
            "contamination_method",
            "contamination_budget",
            "defense",
            "removal_budget"
        ]
    )[
        [
            "f1",
            "fnr",
            "fpr",
            "roc_auc",
            "filter_time",
            "training_time"
        ]
    ].agg(["mean", "std"])

    summary.to_csv(
        OUTPUT_DIR / "defense_summary.csv"
    )

    print("\n========== COMPLETE ==========")
    print("Total experiments:", len(results_df))
    print("Results saved:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
