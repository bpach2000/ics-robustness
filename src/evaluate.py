"""
Performance metrics.

"""

import numpy as np

from sklearn.metrics import (
    precision_recall_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    average_precision_score
)


def calibrate_threshold(y_val, scores):

    precision, recall, thresholds = precision_recall_curve(
        y_val,
        scores
    )

    # Calculate F1 for every candidate threshold
    f1_scores = (
        2 * precision * recall /
        (precision + recall + 1e-12)
    )

    # Last precision-recall point has no threshold
    best_index = np.argmax(f1_scores[:-1])

    best_threshold = thresholds[best_index]

    return float(best_threshold)


def evaluate_model(y_test, scores, threshold):

    # Convert anomaly scores into binary predictions
    predictions = (scores >= threshold).astype(int)

    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "threshold": threshold,
        "precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_test, predictions, zero_division=0
        ),
        "fnr": fn / (fn + tp),
        "fpr": fp / (fp + tn),
        "roc_auc": roc_auc_score(y_test, scores),
        "average_precision": average_precision_score(
            y_test, scores
        ),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp
    }
