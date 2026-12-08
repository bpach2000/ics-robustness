
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from contamination import contaminate


# Configuration
ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "normalized" / "seed_42"
OUTPUT_DIR = ROOT_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BUDGET = 0.10
SAMPLE_SIZE = 1000

NORMAL_COLOR = "#0C234B"
CONTAMINATION_COLOR = "#AB0520"

METHODS = {
    "random": "Random Injection",
    "similarity": "Similarity-Targeted Injection",
    "feature_noise": "Feature Noise"
}

DESCRIPTIONS = {
    "random": "Randomly selected attack observations",
    "similarity": "Attack observations resembling normal behavior",
    "feature_noise": "Perturbed normal observations"
}


def load_data():

    normal = pd.read_parquet(
        DATA_DIR / "train_normal.parquet"
    )

    attack = pd.read_parquet(
        DATA_DIR / "train_attack.parquet"
    )

    # Exclude non-feature columns
    excluded = {
        "timestamp",
        "label",
        "normal/attack",
        "unnamed: 0"
    }

    features = [
        col for col in normal.columns
        if col.strip().lower() not in excluded
    ]

    X_normal = normal[features].to_numpy()
    X_attack = attack[features].to_numpy()

    return X_normal, X_attack


def plot_contamination():

    X_normal, X_attack = load_data()

    rng = np.random.default_rng(SEED)

    # Match the LOF training pool size
    indices = rng.choice(
        len(X_normal),
        size=min(50000, len(X_normal)),
        replace=False
    )

    X_normal = X_normal[indices]

    # Fit PCA on clean normal data only
    pca = PCA(n_components=2)
    pca.fit(X_normal)

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 6),
        sharex=True,
        sharey=True
    )

    for ax, (method, title) in zip(axes, METHODS.items()):

        X_contaminated, k, mask = contaminate(
            X_normal,
            X_attack,
            method,
            BUDGET,
            SEED,
            return_mask=True
        )

        X_projected = pca.transform(X_contaminated)

        normal_points = X_projected[~mask]
        contaminated_points = X_projected[mask]

        # Subsample for visual clarity
        normal_indices = rng.choice(
            len(normal_points),
            size=min(SAMPLE_SIZE, len(normal_points)),
            replace=False
        )

        contaminated_indices = rng.choice(
            len(contaminated_points),
            size=min(100, len(contaminated_points)),
            replace=False
        )

        normal_points = normal_points[normal_indices]
        contaminated_points = contaminated_points[
            contaminated_indices
        ]

        ax.scatter(
            normal_points[:, 0],
            normal_points[:, 1],
            color=NORMAL_COLOR,
            alpha=0.35,
            s=18,
            label="Normal observations"
        )

        ax.scatter(
            contaminated_points[:, 0],
            contaminated_points[:, 1],
            color=CONTAMINATION_COLOR,
            alpha=0.85,
            s=30,
            label="Injected or perturbed"
        )

        ax.set_title(
            title,
            fontsize=17,
            fontweight="bold",
            pad=15
        )

        ax.set_xlabel("Principal Component 1")
        ax.grid(alpha=0.15)

        ax.text(
            0.5, -0.18,
            DESCRIPTIONS[method],
            transform=ax.transAxes,
            ha="center",
            fontsize=11
        )

    axes[0].set_ylabel("Principal Component 2")

    fig.suptitle(
        "SWaT Dataset: Training Data Contamination Methods",
        fontsize=22,
        fontweight="bold"
    )

    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        fontsize=12,
        frameon=False
    )

    fig.tight_layout(rect=[0, 0.12, 1, 0.90])

    fig.savefig(
        OUTPUT_DIR / "contamination_methods.png",
        dpi=300,
        bbox_inches="tight"
    )

    fig.savefig(
        OUTPUT_DIR / "contamination_methods.svg",
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Contamination visualization saved.")


if __name__ == "__main__":
    plot_contamination()
