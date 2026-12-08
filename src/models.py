"""
Anomaly detection model configurations.

Principal Component Analysis (PCA):
Detects anomalies using deviations from learned principal components.
Retains 90% of the variance.

One-Class SVM (OCSVM):
Learns a boundary surrounding normal observations.
RBF kernel, nu=0.01, gamma=scale.

Isolation Forest (IForest):
Identifies observations that are easier to isolate through
random tree partitions.
100 trees, 256 samples per tree.

Local Outlier Factor (LOF):
Detects observations with unusually low density relative
to their neighbors.
20 nearest neighbors.
"""

import numpy as np

from pyod.models.pca import PCA
from pyod.models.ocsvm import OCSVM
from pyod.models.iforest import IForest
from pyod.models.lof import LOF


# Model settings
MODEL_NAMES = ["PCA", "OCSVM", "IForest", "LOF"]

CONTAMINATION = 0.05
SUBSAMPLE_SIZE = 50000


# Initialize the selected anomaly detection model
# using its specified configuration.
def create_model(name, seed):

    if name == "PCA":
        return PCA(n_components=0.90, contamination=CONTAMINATION, random_state=seed)

    elif name == "OCSVM":
        return OCSVM(kernel="rbf", nu=0.01, gamma="scale", contamination=CONTAMINATION)

    elif name == "IForest":
        return IForest(n_estimators=100, max_samples=256, contamination=CONTAMINATION, random_state=seed, n_jobs=6)

    elif name == "LOF":
        return LOF(n_neighbors=20, metric="minkowski", novelty=True, contamination=CONTAMINATION, n_jobs=6)

    else:
        raise ValueError(f"Unknown model: {name}")


# Select training observations based on the model.
# Use reproducible subsampling for OCSVM and LOF.
def select_training_data(X_train, name, seed):

    # Limit OCSVM and LOF to 50,000 training observations.
    if name in ["OCSVM", "LOF"]:

        rng = np.random.default_rng(seed)

        indices = rng.choice(len(X_train), size=min(SUBSAMPLE_SIZE, len(X_train)), replace=False)

        return X_train[indices]

    # Use the full training dataset for PCA and Isolation Forest.
    return X_train