"""
Training data contamination.

Three contamination methods:
1. Random injection
2. Similarity-targeted injection
3. Feature-noise injection

Optionally track contaminated observations for experimental analysis.
"""

import numpy as np


# Experiment settings
METHODS = ["random", "similarity", "feature_noise"]
BUDGETS = [0.01, 0.03, 0.05, 0.10]
NOISE_LEVEL = 0.15


# Randomly select attack observations and append them
# to the normal training dataset.
def random_injection(X_clean, X_attack, budget, seed, return_mask=False):

    rng = np.random.default_rng(seed)

    # Calculate the number of observations to inject.
    k = int(budget * len(X_clean))
    k = min(k, len(X_attack))

    # Randomly select attack observations.
    indices = rng.choice(len(X_attack), size=k, replace=False)
    injected = X_attack[indices]

    # Append attack observations to the clean training data.
    X_contaminated = np.vstack([X_clean, injected])

    # Record the locations of injected attack observations.
    if return_mask:
        mask = np.zeros(len(X_contaminated), dtype=bool)
        mask[len(X_clean):] = True

        return X_contaminated, k, mask

    return X_contaminated, k


# Select attack observations closest to the centroid
# of the normal training dataset.
def similarity_injection(X_clean, X_attack, budget, return_mask=False):

    # Calculate the number of observations to inject.
    k = int(budget * len(X_clean))
    k = min(k, len(X_attack))

    # Calculate the clean training centroid.
    centroid = X_clean.mean(axis=0)

    # Calculate the distance of each attack from the centroid.
    distances = np.linalg.norm(X_attack - centroid, axis=1)

    # Select attack observations with the smallest distances.
    indices = np.argsort(distances, kind="stable")[:k]
    injected = X_attack[indices]

    # Append attack observations to the clean training data.
    X_contaminated = np.vstack([X_clean, injected])

    # Record the locations of injected attack observations.
    if return_mask:
        mask = np.zeros(len(X_contaminated), dtype=bool)
        mask[len(X_clean):] = True

        return X_contaminated, k, mask

    return X_contaminated, k


# Modify randomly selected normal observations
# using Gaussian noise.
def feature_noise_injection(X_clean, budget, seed, return_mask=False):

    rng = np.random.default_rng(seed)

    # Calculate the number of observations to modify.
    k = int(budget * len(X_clean))

    # Copy the original training data.
    X_contaminated = X_clean.copy()

    # Randomly select normal observations to modify.
    indices = rng.choice(len(X_clean), size=k, replace=False)

    # Calculate the standard deviation of each feature.
    feature_std = X_clean.std(axis=0)

    # Generate Gaussian noise and scale it by feature.
    noise = rng.normal(loc=0.0, scale=NOISE_LEVEL, size=(k, X_clean.shape[1]))
    noise = noise * feature_std

    # Modify selected observations and keep values between 0 and 1.
    X_contaminated[indices] = np.clip(X_clean[indices] + noise, 0.0, 1.0)

    # Record the locations of observations selected for modification.
    if return_mask:
        mask = np.zeros(len(X_clean), dtype=bool)
        mask[indices] = True

        return X_contaminated, k, mask

    return X_contaminated, k


# Apply the selected contamination method.
# Optionally return the locations of contaminated observations.
def contaminate(X_clean, X_attack, method, budget, seed, return_mask=False):

    # Return unchanged training data for clean experiments.
    if budget == 0 or method == "clean":

        X_contaminated = X_clean.copy()

        if return_mask:
            mask = np.zeros(len(X_clean), dtype=bool)
            return X_contaminated, 0, mask

        return X_contaminated, 0

    elif method == "random":
        return random_injection(X_clean, X_attack, budget, seed, return_mask=return_mask)

    elif method == "similarity":
        return similarity_injection(X_clean, X_attack, budget, return_mask=return_mask)

    elif method == "feature_noise":
        return feature_noise_injection(X_clean, budget, seed, return_mask=return_mask)

    else:
        raise ValueError(f"Unknown contamination method: {method}")