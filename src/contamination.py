
"""
Three contamination methods with optional provenance tracking.
"""

import numpy as np


METHODS = [
    "random",
    "similarity",
    "feature_noise"
]

BUDGETS = [0.01, 0.03, 0.05, 0.10]

NOISE_LEVEL = 0.15


def random_injection(
    X_clean, X_attack, budget, seed, return_mask=False
):
    rng = np.random.default_rng(seed)

    # Calculate contamination budget
    k = int(budget * len(X_clean))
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

    if return_mask:
        mask = np.zeros(len(X_contaminated), dtype=bool)
        mask[len(X_clean):] = True

        return X_contaminated, k, mask

    return X_contaminated, k


def similarity_injection(
    X_clean, X_attack, budget, return_mask=False
):
    k = int(budget * len(X_clean))
    k = min(k, len(X_attack))

    # Calculate the clean training centroid
    centroid = X_clean.mean(axis=0)

    # Calculate distance from each attack to the centroid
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

    if return_mask:
        mask = np.zeros(len(X_contaminated), dtype=bool)
        mask[len(X_clean):] = True

        return X_contaminated, k, mask

    return X_contaminated, k


def feature_noise_injection(
    X_clean, budget, seed, return_mask=False
):
    rng = np.random.default_rng(seed)

    k = int(budget * len(X_clean))

    # Copy original data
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

    if return_mask:
        mask = np.zeros(len(X_clean), dtype=bool)
        mask[indices] = True

        return X_contaminated, k, mask

    return X_contaminated, k


def contaminate(
    X_clean,
    X_attack,
    method,
    budget,
    seed,
    return_mask=False
):
    # Handle clean training data
    if budget == 0 or method == "clean":

        X_contaminated = X_clean.copy()

        if return_mask:
            mask = np.zeros(len(X_clean), dtype=bool)
            return X_contaminated, 0, mask

        return X_contaminated, 0

    elif method == "random":

        return random_injection(
            X_clean,
            X_attack,
            budget,
            seed,
            return_mask=return_mask
        )

    elif method == "similarity":

        return similarity_injection(
            X_clean,
            X_attack,
            budget,
            return_mask=return_mask
        )

    elif method == "feature_noise":

        return feature_noise_injection(
            X_clean,
            budget,
            seed,
            return_mask=return_mask
        )

    else:

        raise ValueError(
            f"Unknown contamination method: {method}"
        )
