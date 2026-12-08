"""
Clean baseline experiments.

Evaluate PCA, Isolation Forest, OCSVM, and LOF
using uncontaminated training data.
"""

import argparse
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)

from pyod.models.iforest import IForest
from pyod.models.pca import PCA
from pyod.models.ocsvm import OCSVM
from pyod.models.lof import LOF


# Initialize the selected anomaly detection model.
def detector(name, seed):

    if name == "iforest":
        return IForest(n_estimators=100, max_samples=256, random_state=seed)

    if name == "pca":
        return PCA(n_components=0.90, svd_solver="full")

    if name == "ocsvm":
        return OCSVM(kernel="rbf", nu=0.01, gamma="scale")

    if name == "lof":
        return LOF(n_neighbors=20, novelty=True)

    raise ValueError(name)


# Select the threshold that produces the highest validation F1-score.
def threshold_from_validation(y, scores):

    precision, recall, thresholds = precision_recall_curve(y, scores)

    if not len(thresholds):
        raise ValueError("No valid thresholds")

    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best_index = int(np.argmax(f1))

    return float(thresholds[best_index])


# Run baseline experiments for each model and random seed.
# Save results and calculate summary statistics.
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("input", help="Processed CSV produced by prepare.py")
    parser.add_argument("--models", nargs="+", default=["iforest"], choices=["iforest", "pca", "ocsvm", "lof"])
    parser.add_argument("--output", default="clean_baseline_results.csv")

    args = parser.parse_args()

    # Load the processed dataset.
    df = pd.read_csv(args.input)

    # Separate features from labels.
    y = df["label"].to_numpy(dtype=int)
    X = df.drop(columns=["label", "timestamp"], errors="ignore").to_numpy(dtype=np.float32)

    records = []

    # Run experiments using three random seeds.
    for seed in (42, 123, 456):

        indices = np.arange(len(y))

        # Split data into training, validation, and test partitions.
        train_idx, temp_idx = train_test_split(indices, test_size=0.30, stratify=y, random_state=seed)
        val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=seed)

        # Select normal training observations.
        train_normal_idx = train_idx[y[train_idx] == 0]

        # Fit the scaler using normal training data.
        scaler = MinMaxScaler()
        scaler.fit(X[train_normal_idx])

        # Normalize training, validation, and test data.
        x_train = scaler.transform(X[train_normal_idx]).astype(np.float32)
        x_val = scaler.transform(X[val_idx]).astype(np.float32)
        x_test = scaler.transform(X[test_idx]).astype(np.float32)

        # Train and evaluate each selected model.
        for name in args.models:

            fit_x = x_train

            # Limit OCSVM and LOF to 50,000 training observations.
            if name in ("ocsvm", "lof") and len(fit_x) > 50000:

                rng = np.random.default_rng(seed)
                selected_indices = rng.choice(len(fit_x), size=50000, replace=False)
                fit_x = fit_x[selected_indices]

            # Initialize the model.
            model = detector(name, seed)

            # Train the model and record training time.
            start = time.perf_counter()
            model.fit(fit_x)
            fit_seconds = time.perf_counter() - start

            # Calculate validation anomaly scores and threshold.
            val_scores = model.decision_function(x_val)
            threshold = threshold_from_validation(y[val_idx], val_scores)

            # Calculate test anomaly scores and predictions.
            test_scores = model.decision_function(x_test)
            predicted = (test_scores >= threshold).astype(int)

            # Calculate confusion matrix values.
            tn, fp, fn, tp = confusion_matrix(y[test_idx], predicted, labels=[0, 1]).ravel()

            # Calculate false negative rate.
            if fn + tp:
                fnr = fn / (fn + tp)

            else:
                fnr = float("nan")

            # Calculate false positive rate.
            if fp + tn:
                fpr = fp / (fp + tn)

            else:
                fpr = float("nan")

            # Record experiment settings and results.
            rec = {
                "seed": seed,
                "model": name,
                "condition": "clean",
                "train_count": len(fit_x),
                "threshold": threshold,
                "f1": f1_score(y[test_idx], predicted, zero_division=0),
                "precision": precision_score(y[test_idx], predicted, zero_division=0),
                "recall": recall_score(y[test_idx], predicted, zero_division=0),
                "fnr": fnr,
                "fpr": fpr,
                "roc_auc": roc_auc_score(y[test_idx], test_scores),
                "average_precision": average_precision_score(y[test_idx], test_scores),
                "fit_seconds": fit_seconds
            }

            print(rec, flush=True)
            records.append(rec)

            # Save results after each completed experiment.
            pd.DataFrame(records).to_csv(args.output, index=False)

    # Calculate mean and standard deviation across seeds.
    results_df = pd.DataFrame(records)
    summary = results_df.groupby("model")[["f1", "fnr", "fpr"]].agg(["mean", "std"])

    print("\nMean and SD over seeds:")
    print(summary)


# Start the baseline experiments.
if __name__ == "__main__":
    main()