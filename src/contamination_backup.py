"""
Three contamination methods.

"""

import numpy as np


METHODS = [
    "random",
    "similarity",
    "feature_noise"
]

BUDGETS = [0.01, 0.03, 0.05, 0.10]

NOISE_LEVEL = 0.15


def random_injection(X_clean, X_attack, budget, seed):

    rng = np.random.default_rng(seed)

    # Calculate contamination budget
    k = int(budget * len(X_clean))

    # Do not exceed the available attack pool
    k = min(k, len(X_attack))

    # Randomly select attack observations
    indices = rng.choice(
        len(X_attack),
        size=k,
        replace=False
    )

    injected = X_attack[indices]

    # Append attack observations
    X_contaminated = np.vstack(
        [X_clean, injected]
    )

    return X_contaminated, k


def similarity_injection(X_clean, X_attack, budget):

    k = int(budget * len(X_clean))

    k = min(k, len(X_attack))

    # Calculate the clean training centroid
    centroid = X_clean.mean(axis=0)

    # Euclidean distance from each attack
    # observation to the clean centroid
    distances = np.linalg.norm(
        X_attack - centroid,
        axis=1
    )

    # Select the closest attack observations
    indices = np.argsort(
        distances,
        kind="stable"
    )[:k]

    injected = X_attack[indices]

    X_contaminated = np.vstack(
        [X_clean, injected]
    )

    return X_contaminated, k


def feature_noise_injection(X_clean, budget, seed):

    rng = np.random.default_rng(seed)

    k = int(budget * len(X_clean))

    # Copy the original data
    X_contaminated = X_clean.copy()

    # Select normal observations to modify
    indices = rng.choice(
        len(X_clean),
        size=k,
        replace=False
    )

    # Calculate standard deviation of each feature
    feature_std = X_clean.std(axis=0)

    # Generate scaled Gaussian noise
    noise = rng.normal(
        loc=0.0,
        scale=NOISE_LEVEL,
        size=(k, X_clean.shape[1])
    )

    noise = noise * feature_std

    # Modify selected observations
    X_contaminated[indices] = np.clip(
        X_clean[indices] + noise,
        0.0,
        1.0
    )

    return X_contaminated, k


def contaminate(X_clean, X_attack, method, budget, seed):

    if method == "random":

        return random_injection(
            X_clean, X_attack, budget, seed
        )

    elif method == "similarity":

        return similarity_injection(
            X_clean, X_attack, budget
        )

    elif method == "feature_noise":

        return feature_noise_injection(
            X_clean, budget, seed
        )

    else:

        raise ValueError(
            f"Unknown contamination method: {method}"
        )
