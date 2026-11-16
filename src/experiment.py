"""
Automate experiment runs.

"""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from baseline import load_data

from models import (
    MODEL_NAMES,
    create_model,
    select_training_data
)

from evaluate import (
    calibrate_threshold,
    evaluate_model
)

from contamination import (
    METHODS,
    BUDGETS,
    contaminate
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "normalized"
OUTPUT_DIR = ROOT_DIR / "results" / "contamination"

SEEDS = [42, 123, 456]
# SEEDS = [42]
# MODEL_NAMES = ["LOF"]
# METHODS = ["random"]
# BUDGETS = [0.01]

def run_experiment(name, seed, method, budget, data, X_attack):

    X_train, X_val, y_val, X_test, y_test = data

    print(
        f"\n========== {name} | SEED {seed} | "
        f"{method} | {budget:.0%} ==========",
        flush=True
    )

    # Use the same clean training data as baseline
    X_clean = select_training_data(
        X_train,
        name,
        seed
    )

    # Apply training-time contamination
    X_fit, k = contaminate(
        X_clean,
        X_attack,
        method,
        budget,
        seed
    )

    print("Clean training shape:", X_clean.shape)
    print("Contaminated training shape:", X_fit.shape)
    print("Manipulated observations:", k)

    # Validate contaminated dataset
    assert X_fit.shape[1] == 44
    assert np.isfinite(X_fit).all()

    if method == "feature_noise":

        assert len(X_fit) == len(X_clean)

    else:

        assert len(X_fit) == len(X_clean) + k

    # Initialize model
    model = create_model(name, seed)

    # Train on contaminated data
    print("Training model...", flush=True)

    start = perf_counter()

    model.fit(X_fit)

    training_time = perf_counter() - start

    # Score original validation data
    print("Scoring validation data...", flush=True)

    val_scores = model.decision_function(X_val)

    # Recalibrate threshold for this model
    threshold = calibrate_threshold(
        y_val,
        val_scores
    )

    # Score original test data
    print("Scoring test data...", flush=True)

    test_scores = model.decision_function(X_test)

    # Evaluate model
    metrics = evaluate_model(
        y_test,
        test_scores,
        threshold
    )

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


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for seed in SEEDS:

        # Load original normalized datasets
        data = load_data(seed)

        attack = pd.read_parquet(
            DATA_DIR / f"seed_{seed}" / "train_attack.parquet"
        )

        assert attack["label"].eq(1).all()

        X_attack = attack.drop(
            columns=["label"]
        ).to_numpy()

        assert X_attack.shape[1] == 44

        for name in MODEL_NAMES:

            for method in METHODS:

                for budget in BUDGETS:

                    percent = int(budget * 100)

                    output_file = OUTPUT_DIR / (
                        f"{name}_seed_{seed}_"
                        f"{method}_{percent}pct.csv"
                    )

                    # Resume completed experiments
                    if output_file.exists():

                        print(
                            f"Skipping: {output_file.name}"
                        )

                        result = pd.read_csv(
                            output_file
                        ).iloc[0].to_dict()

                    else:

                        result = run_experiment(
                            name,
                            seed,
                            method,
                            budget,
                            data,
                            X_attack
                        )

                        pd.DataFrame([result]).to_csv(
                            output_file,
                            index=False
                        )

                    results.append(result)

    # Save all contamination results
    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "contamination_results.csv",
        index=False
    )

    # Aggregate results across random seeds
    summary = results_df.groupby(
        [
            "model",
            "contamination_method",
            "contamination_budget"
        ]
    )[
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
        OUTPUT_DIR / "contamination_summary.csv"
    )

    print("\n========== CONTAMINATION SUMMARY ==========")

    print(summary.round(4).to_string())

    print("\nTotal experiments:", len(results))

    print("All contamination experiments complete!")


if __name__ == "__main__":
    main()