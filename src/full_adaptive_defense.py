"""
Full 39-condition validation-guided LOF defense.

Record:
- Number of contaminated observations removed (appended attacks or noise-selected rows).
- Number of legitimate normal observations removed.
- Percentage of contaminated observations successfully removed.
- Remaining contamination in the filtered training dataset.
- Final LOF precision, recall, FPR, FNR, and F1.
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

SEEDS = (42, 123, 456)
METHODS = ("random", "similarity", "feature_noise")
CONTAMINATION_BUDGETS = (0.01, 0.03, 0.05, 0.10)
REMOVAL_BUDGETS = (0.00, 0.01, 0.03, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10)
OUTPUT_DIR = Path("results/full_adaptive_defense")


def load_attack_features(seed, X_train):
    """Load attacks with exactly the same ordered features as X_train."""
    path = Path(f"data/normalized/seed_{seed}/train_attack.parquet")
    attacks = pd.read_parquet(path)

    if isinstance(X_train, pd.DataFrame):
        features = list(X_train.columns)
        missing = [name for name in features if name not in attacks.columns]
        if missing:
            raise ValueError(f"Attack data missing features: {missing}")
        return attacks.loc[:, features].to_numpy()

    # For numpy inputs, use the known model feature columns from the
    # normalized parquet. Verify feature count; verify column ordering
    # against preprocessing code before relying on these results.
    excluded = {"label", "timestamp", "normal/attack", "unnamed: 0"}
    features = [c for c in attacks.columns if c.strip().lower() not in excluded]
    if len(features) != X_train.shape[1]:
        raise ValueError(
            f"Attack has {len(features)} features; training has "
            f"{X_train.shape[1]}. Check feature selection/order."
        )
    return attacks.loc[:, features].to_numpy()


def as_numpy(x):
    return x.to_numpy() if hasattr(x, "to_numpy") else np.asarray(x)


def prepare_contamination(X_clean, X_train, seed, method, budget):
    """Track provenance for diagnostics only; never use it for selection."""
    X_attack = None
    if budget > 0 and method in ("random", "similarity"):
        X_attack = load_attack_features(seed, X_train)
    X_fit, k, mask = contaminate(
        X_clean, X_attack, method, budget, seed, return_mask=True
    )
    if mask.shape != (len(X_fit),) or mask.dtype != bool or mask.sum() != k:
        raise ValueError("Invalid contamination provenance")
    kind = "none" if budget == 0 else (
        "noise_selected_normal" if method == "feature_noise" else "appended_attack"
    )
    return X_fit, mask, kind


def build_conditions(smoke=False):
    conditions = []
    for seed in ((42,) if smoke else SEEDS):
        conditions.append((seed, "clean", 0.0))
        for method in METHODS:
            for budget in ((0.10,) if smoke else CONTAMINATION_BUDGETS):
                conditions.append((seed, method, budget))
    return conditions


def run_experiment(seed, method, budget):
    X_train, X_val, y_val, X_test, y_test = load_data(seed)
    X_clean = as_numpy(select_training_data(X_train, "LOF", seed))
    X_val, y_val = as_numpy(X_val), as_numpy(y_val).ravel()
    X_test, y_test = as_numpy(X_test), as_numpy(y_test).ravel()

    X_fit, contaminated, contamination_type = prepare_contamination(
        X_clean, X_train, seed, method, budget
    )
    n_contaminated = int(contaminated.sum())
    n_clean = len(X_fit) - n_contaminated

    cal_idx, select_idx = train_test_split(
        np.arange(len(y_val)), test_size=0.5,
        random_state=seed, stratify=y_val
    )
    X_cal, y_cal = X_val[cal_idx], y_val[cal_idx]
    X_select, y_select = X_val[select_idx], y_val[select_idx]

    # One Isolation Forest and one anomaly ranking per condition.
    iforest = create_model("IForest", seed)
    iforest.fit(X_fit)
    scores = np.asarray(iforest.decision_function(X_fit)).ravel()
    ranking = np.argsort(scores)  # highest = most suspicious

    candidate_rows = []
    best = None
    baseline_model = None
    for removal_budget in REMOVAL_BUDGETS:
        n_remove = int(len(X_fit) * removal_budget)
        keep = np.ones(len(X_fit), dtype=bool)
        if n_remove:
            keep[ranking[-n_remove:]] = False
        X_filtered = X_fit[keep]
        contaminated_removed = int(np.sum(contaminated & ~keep))
        clean_removed = int(np.sum(~contaminated & ~keep))
        remaining = n_contaminated - contaminated_removed
        audit = {
            "contamination_type": contamination_type,
            "n_contaminated": n_contaminated,
            "n_clean": n_clean,
            "initial_contamination": n_contaminated / len(X_fit),
            "n_remaining": int(keep.sum()),
            "contaminated_removed": contaminated_removed,
            "clean_removed": clean_removed,
            "contamination_removal_recall": contaminated_removed / n_contaminated if n_contaminated else None,
            "clean_removal_rate": clean_removed / n_clean if n_clean else None,
            "filter_precision": contaminated_removed / n_remove if n_remove else None,
            "remaining_contaminated": remaining,
            "remaining_contamination": remaining / len(X_filtered),
        }

        lof = create_model("LOF", seed)
        lof.fit(X_filtered)
        threshold = calibrate_threshold(
            y_cal, lof.decision_function(X_cal)
        )
        val_metrics = evaluate_model(
            y_select, lof.decision_function(X_select), threshold
        )
        val_f1 = float(val_metrics["f1"])
        candidate_rows.append({
            "seed": seed, "method": method, "contamination_budget": budget,
            "removal_budget": removal_budget, "n_train": len(X_fit),
            "n_removed": n_remove, "selection_f1": val_f1,
            **audit,
            "selection_precision": val_metrics.get("precision"),
            "selection_fpr": val_metrics.get("fpr"),
            "selection_recall": val_metrics.get("recall"),
            "selection_fnr": val_metrics.get("fnr"),
        })
        print(f"  removal={removal_budget:.0%}  "
              f"removed={n_remove:5d}  contaminated={contaminated_removed}  "
              f"normal={clean_removed}  selection_F1={val_f1:.4f}", flush=True)

        # Strict > means earlier/smaller removal wins ties.
        if best is None or val_f1 > best["selection_f1"]:
            best = {
                **audit,
                "model": lof, "threshold": threshold,
                "removal_budget": removal_budget,
                "selection_f1": val_f1,
            }
        if removal_budget == 0:
            baseline_model, baseline_threshold = lof, threshold

    baseline_test = evaluate_model(
        y_test, baseline_model.decision_function(X_test), baseline_threshold
    )
    selected_test = evaluate_model(
        y_test, best["model"].decision_function(X_test), best["threshold"]
    )
    row = {
        "seed": seed, "method": method, "contamination_budget": budget,
        "selected_removal_budget": best["removal_budget"],
        "n_train": len(X_fit),
        "n_removed": len(X_fit) - best["n_remaining"],
        "selection_f1": best["selection_f1"],
        **{k: best[k] for k in audit},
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
        "test_f1_gain": selected_test["f1"] - baseline_test["f1"],
    }
    print(f"  SELECTED {best['removal_budget']:.0%} | "
          f"test F1={row['test_f1']:.4f} | "
          f"unfiltered F1={row['unfiltered_test_f1']:.4f} | "
          f"gain={row['test_f1_gain']:+.4f}", flush=True)
    return row, candidate_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true",
                        help="Run seed 42 clean and all three methods at 10%%")
    args = parser.parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    conditions = build_conditions(args.smoke)
    results, candidates = [], []
    prefix = "smoke_" if args.smoke else ""
    for i, (seed, method, budget) in enumerate(conditions, 1):
        print(f"\n[{i}/{len(conditions)}] seed={seed}, "
              f"method={method}, contamination={budget:.0%}", flush=True)
        row, candidate_rows = run_experiment(seed, method, budget)
        results.append(row)
        candidates.extend(candidate_rows)
        # Save after each completed condition so partial progress survives.
        pd.DataFrame(results).to_csv(
            OUTPUT_DIR / f"{prefix}adaptive_results.csv", index=False
        )
        pd.DataFrame(candidates).to_csv(
            OUTPUT_DIR / f"{prefix}candidate_selection.csv", index=False
        )
    print("\nFinished. Files saved to", OUTPUT_DIR, flush=True)


if __name__ == "__main__":
    main()