"""
Training data contamination visualization.

Visualize random injection, similarity-targeted injection,
and feature-noise contamination using the SWaT dataset.

Use PCA to project the training observations into two dimensions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from contamination import contaminate


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "normalized" / "seed_42"
OUTPUT_DIR = ROOT_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Visualization settings
SEED = 42
BUDGET = 0.10
SAMPLE_SIZE = 1000


# University of Arizona colors
NORMAL_COLOR = "#0C234B"
CONTAMINATION_COLOR = "#AB0520"


# Contamination methods
METHODS = {
    "random": "Random Injection",
    "similarity": "Similarity-Targeted Injection",
    "feature_noise": "Feature Noise"
}


# Contamination method descriptions
DESCRIPTIONS = {
    "random": "Randomly selected attack observations",
    "similarity": "Attack observations resembling normal behavior",
    "feature_noise": "Perturbed normal observations"
}


# Load normal and attack training observations.
# Select the same features from both datasets.
def load_data():

    normal = pd.read_parquet(DATA_DIR / "train_normal.parquet")
    attack = pd.read_parquet(DATA_DIR / "train_attack.parquet")

    # Exclude columns that are not used for model training.
    excluded = {
        "timestamp",
        "label",
        "normal/attack",
        "unnamed: 0"
    }

    features = []

    for column in normal.columns:
        if column.strip().lower() not in excluded:
            features.append(column)

    # Convert model features into NumPy arrays.
    X_normal = normal[features].to_numpy()
    X_attack = attack[features].to_numpy()

    return X_normal, X_attack


# Generate contaminated training data and visualize each method.
# Use PCA to reduce the data to two dimensions.
def plot_contamination():

    # Load normal and attack training observations.
    X_normal, X_attack = load_data()

    rng = np.random.default_rng(SEED)

    # Match the LOF training pool size.
    indices = rng.choice(len(X_normal), size=min(50000, len(X_normal)), replace=False)

    X_normal = X_normal[indices]

    # Fit PCA using clean normal observations only.
    pca = PCA(n_components=2)
    pca.fit(X_normal)

    # Create three plots with shared axes.
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharex=True, sharey=True)

    # Generate a visualization for each contamination method.
    for ax, (method, title) in zip(axes, METHODS.items()):

        # Apply contamination and track contaminated observations.
        X_contaminated, k, mask = contaminate(X_normal, X_attack, method, BUDGET, SEED, return_mask=True)

        # Project contaminated training data into two dimensions.
        X_projected = pca.transform(X_contaminated)

        # Separate clean and contaminated observations.
        normal_points = X_projected[~mask]
        contaminated_points = X_projected[mask]

        # Select a subset of observations for visual clarity.
        normal_indices = rng.choice(len(normal_points), size=min(SAMPLE_SIZE, len(normal_points)), replace=False)

        contaminated_indices = rng.choice(len(contaminated_points), size=min(100, len(contaminated_points)), replace=False)

        normal_points = normal_points[normal_indices]
        contaminated_points = contaminated_points[contaminated_indices]

        # Plot normal observations.
        ax.scatter(normal_points[:, 0], normal_points[:, 1], color=NORMAL_COLOR, alpha=0.35, s=18, label="Normal observations")

        # Plot injected or perturbed observations.
        ax.scatter(contaminated_points[:, 0], contaminated_points[:, 1], color=CONTAMINATION_COLOR, alpha=0.85, s=30, label="Injected or perturbed")

        # Configure subplot title and axis labels.
        ax.set_title(title, fontsize=17, fontweight="bold", pad=15)
        ax.set_xlabel("Principal Component 1")
        ax.grid(alpha=0.15)

        # Add a description of the contamination method.
        ax.text(0.5, -0.18, DESCRIPTIONS[method], transform=ax.transAxes, ha="center", fontsize=11)

    # Set the shared vertical axis label.
    axes[0].set_ylabel("Principal Component 2")

    # Set the main figure title.
    fig.suptitle("SWaT Dataset: Training Data Contamination Methods", fontsize=22, fontweight="bold")

    # Retrieve legend labels from the first subplot.
    handles, labels = axes[0].get_legend_handles_labels()

    # Create a shared legend.
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=12, frameon=False)

    # Adjust figure spacing.
    fig.tight_layout(rect=[0, 0.12, 1, 0.90])

    # Save the figure as a high-resolution PNG.
    fig.savefig(OUTPUT_DIR / "contamination_methods.png", dpi=300, bbox_inches="tight")

    # Save the figure as a scalable vector graphic.
    fig.savefig(OUTPUT_DIR / "contamination_methods.svg", bbox_inches="tight")

    plt.close(fig)

    print("Contamination visualization saved.")


# Generate contamination visualizations.
if __name__ == "__main__":
    plot_contamination()