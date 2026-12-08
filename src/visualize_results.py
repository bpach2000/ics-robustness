
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT_DIR / "results" / "full_adaptive_defense"
OUTPUT_DIR = ROOT_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BLUE = "#0C234B"
RED = "#AB0520"
GRAY = "#8D99AE"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 18,
    "axes.titleweight": "bold",
    "axes.labelsize": 13,
    "legend.fontsize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

results = pd.read_csv(
    RESULTS_DIR / "adaptive_results.csv"
)

candidates = pd.read_csv(
    RESULTS_DIR / "candidate_selection.csv"
)

# Rename columns for compatibility with plotting functions
results = results.rename(columns={
    "contamination_budget": "budget",
    "unfiltered_test_f1": "unfiltered_f1"
})

candidates = candidates.rename(columns={
    "contamination_budget": "budget"
})

def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:
        fig.savefig(
            OUTPUT_DIR / f"{name}.{extension}",
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )

    plt.close(fig)

    print(f"Saved: {name}")


# Graph 1: Defense effectiveness across contamination methods

def plot_defense_comparison():

    methods = {
        "random": "Random Injection",
        "similarity": "Similarity-Targeted Injection",
        "feature_noise": "Feature Noise"
    }

    fig, axes = plt.subplots(
        1, 3,
        figsize=(18, 5),
        sharey=True
    )

    for ax, (method, title) in zip(axes, methods.items()):

        data = results[
            results["method"] == method
        ]

        summary = data.groupby("budget").agg(
            unfiltered_mean=("unfiltered_f1", "mean"),
            unfiltered_std=("unfiltered_f1", "std"),
            adaptive_mean=("test_f1", "mean"),
            adaptive_std=("test_f1", "std")
        )

        x = np.arange(len(summary))
        width = 0.35

        ax.bar(
            x - width / 2,
            summary["unfiltered_mean"],
            width,
            yerr=summary["unfiltered_std"],
            capsize=3,
            color=RED,
            label="Unfiltered LOF"
        )

        ax.bar(
            x + width / 2,
            summary["adaptive_mean"],
            width,
            yerr=summary["adaptive_std"],
            capsize=3,
            color=BLUE,
            label="Adaptive LOF"
        )

        ax.set_title(title)
        ax.set_xticks(x)

        ax.set_xticklabels([
            f"{b:.0%}" for b in summary.index
        ])

        ax.set_xlabel("Contamination Budget")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.2)

    axes[0].set_ylabel("Mean Test F1 Score")
    axes[0].legend()

    fig.suptitle(
        "SWaT: Effectiveness of Adaptive Preprocessing",
        fontsize=22,
        fontweight="bold"
    )

    save_figure(fig, "defense_comparison")


# Graph 2: Optimal filtering percentage

def plot_filtering_optimization():

    data = candidates[
        (candidates["method"] == "random") &
        np.isclose(candidates["budget"], 0.10)
    ]

    summary = data.groupby(
        "removal_budget"
    )["selection_f1"].mean()

    x = summary.index.to_numpy() * 100
    y = summary.to_numpy()

    best_index = np.argmax(y)

    fig, ax = plt.subplots(figsize=(10, 6))

    ax.plot(
        x, y,
        color=BLUE,
        marker="o",
        linewidth=2.5,
        markersize=7
    )

    ax.scatter(
        x[best_index],
        y[best_index],
        color=RED,
        s=140,
        zorder=5,
        label="Best mean validation F1"
    )

    ax.axvline(
        x[best_index],
        color=RED,
        linestyle="--",
        alpha=0.6
    )

    ax.annotate(
        f"Best removal: {x[best_index]:.0f}%\n"
        f"F1: {y[best_index]:.3f}",
        xy=(x[best_index], y[best_index]),
        xytext=(12, 20),
        textcoords="offset points"
    )

    ax.set_title(
        "SWaT: Effect of Filtering Percentage\n"
        "10% Random Injection"
    )

    ax.set_xlabel("Training Data Removed (%)")
    ax.set_ylabel("Mean Validation F1 Score")

    # Uniform x-axis from 0% to 10%
    ax.set_xticks(np.arange(0, 11, 1))
    ax.set_xlim(-0.5, 10.5)

    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")

    save_figure(fig, "filtering_optimization")


# Graph 3: Contamination removal vs normal data loss

def plot_data_preservation():

    data = candidates[
        (candidates["method"] == "random") &
        np.isclose(candidates["budget"], 0.10)
    ]

    summary = data.groupby("removal_budget").agg(
        contaminated=("contaminated_removed", "mean"),
        normal=("clean_removed", "mean")
    )

    x = np.arange(len(summary))

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        x,
        summary["contaminated"],
        color=RED,
        label="Injected attack observations removed"
    )

    ax.bar(
        x,
        summary["normal"],
        bottom=summary["contaminated"],
        color=BLUE,
        label="Normal observations removed"
    )

    ax.set_xticks(x)

    ax.set_xticklabels([
        f"{b:.0%}" for b in summary.index
    ])

    ax.set_title(
        "SWaT: Contamination Removal vs. Normal Data Loss\n"
        "10% Random Injection"
    )

    ax.set_xlabel("Filtering Percentage")
    ax.set_ylabel("Mean Number of Observations Removed")
    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    save_figure(fig, "data_preservation")


# Graph 4: Adaptive removal selection

def plot_selected_removal():

    data = results[results["budget"] > 0]

    summary = data.pivot_table(
        index="method",
        columns="budget",
        values="selected_removal_budget",
        aggfunc="mean"
    )

    summary = summary.reindex([
        "random",
        "similarity",
        "feature_noise"
    ])

    fig, ax = plt.subplots(figsize=(9, 5))

    values = summary.to_numpy() * 100

    image = ax.imshow(
        values,
        cmap="Blues",
        vmin=0,
        vmax=10,
        aspect="auto"
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):

            value = values[i, j]

            ax.text(
                j, i,
                f"{value:.2f}%",
                ha="center",
                va="center",
                color="white" if value >= 5 else BLUE,
                fontweight="bold"
            )

    ax.set_xticks(range(len(summary.columns)))

    ax.set_xticklabels([
        f"{b:.0%}" for b in summary.columns
    ])

    ax.set_yticks(range(len(summary.index)))

    ax.set_yticklabels([
        "Random Injection",
        "Similarity-Targeted",
        "Feature Noise"
    ])

    ax.set_xlabel("Contamination Budget")

    ax.set_title(
        "SWaT: Adaptively Selected Removal Percentages"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Mean Removal (%)"
    )

    save_figure(fig, "adaptive_removal_heatmap")


if __name__ == "__main__":

    plot_defense_comparison()
    plot_filtering_optimization()
    plot_data_preservation()
    plot_selected_removal()

    print("All figures generated successfully.")
