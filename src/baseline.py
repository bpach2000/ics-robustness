"""SWaT clean-data baseline: Isolation Forest, PCA, OCSVM, LOF (PyOD)."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, average_precision_score
from pyod.models.iforest import IForest
from pyod.models.pca import PCA
from pyod.models.ocsvm import OCSVM
from pyod.models.lof import LOF


def detector(name, seed):
    if name == 'iforest': return IForest(n_estimators=100, max_samples=256, random_state=seed)
    if name == 'pca': return PCA(n_components=0.90, svd_solver='full')
    if name == 'ocsvm': return OCSVM(kernel='rbf', nu=0.01, gamma='scale')
    if name == 'lof': return LOF(n_neighbors=20, novelty=True)
    raise ValueError(name)


def threshold_from_validation(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    if not len(thresholds): raise ValueError('No valid thresholds')
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('input', help='Processed CSV produced by prepare.py')
    p.add_argument('--models', nargs='+', default=['iforest'], choices=['iforest', 'pca', 'ocsvm', 'lof'])
    p.add_argument('--output', default='clean_baseline_results.csv')
    
    args = p.parse_args()
    df = pd.read_csv(args.input)
    y = df['label'].to_numpy(dtype=int)
    X = df.drop(columns=['label', 'timestamp'], errors='ignore').to_numpy(dtype=np.float32)
    records = []
    
    for seed in (42, 123, 456):
        indices = np.arange(len(y))
        train_idx, temp_idx = train_test_split(indices, test_size=0.30, stratify=y, random_state=seed)
        val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, stratify=y[temp_idx], random_state=seed)
        
        # Only normal training records are used for detector fitting.
        train_normal_idx = train_idx[y[train_idx] == 0]
        scaler = MinMaxScaler().fit(X[train_normal_idx])
        x_train = scaler.transform(X[train_normal_idx]).astype(np.float32)
        x_val = scaler.transform(X[val_idx]).astype(np.float32)
        x_test = scaler.transform(X[test_idx]).astype(np.float32)
        for name in args.models:
            
            # Reproducible 50k training subsample for costly detectors.
            fit_x = x_train
            if name in ('ocsvm', 'lof') and len(fit_x) > 50000:
                rng = np.random.default_rng(seed)
                fit_x = fit_x[rng.choice(len(fit_x), size=50000, replace=False)]
            model = detector(name, seed)
            start = time.perf_counter()
            model.fit(fit_x)
            fit_seconds = time.perf_counter() - start
            
            # PyOD decision_function: larger scores indicate greater abnormality.
            val_scores = model.decision_function(x_val)
            threshold = threshold_from_validation(y[val_idx], val_scores)
            test_scores = model.decision_function(x_test)
            predicted = (test_scores >= threshold).astype(int)
            tn, fp, fn, tp = confusion_matrix(y[test_idx], predicted, labels=[0, 1]).ravel()
            rec = dict(seed=seed, model=name, condition='clean', train_count=len(fit_x),
                threshold=threshold, f1=f1_score(y[test_idx], predicted, zero_division=0),
                precision=precision_score(y[test_idx], predicted, zero_division=0),
                recall=recall_score(y[test_idx], predicted, zero_division=0),
                fnr=fn / (fn + tp) if fn + tp else float('nan'),
                fpr=fp / (fp + tn) if fp + tn else float('nan'),
                roc_auc=roc_auc_score(y[test_idx], test_scores),
                average_precision=average_precision_score(y[test_idx], test_scores),
                fit_seconds=fit_seconds)
            print(rec, flush=True)
            records.append(rec)
            
            pd.DataFrame(records).to_csv(args.output, index=False)
    print('\nMean and SD over seeds:')
    print(pd.DataFrame(records).groupby('model')[['f1','fnr','fpr']].agg(['mean','std']))

if __name__ == '__main__':
    main()
