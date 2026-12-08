"""
Adaptive defense results visualization.

Generate figures comparing detection performance, filtering
percentages, contamination removal, and normal data loss.

Use experimental results from the full adaptive defense.
"""

from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT_DIR / "results" / "full_adaptive_defense"
OUTPUT_DIR = ROOT_DIR / "results" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# University of Arizona colors
BLUE = "#0C234B"
RED = "#AB0520"
GRAY = "#8D99AE"


# Default figure formatting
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


# Load experimental results.
results = pd.read_csv(RESULTS_DIR / "adaptive_results.csv")
candidates = pd.read_csv(RESULTS_DIR / "candidate_selection.csv")


# Rename columns for compatibility with plotting functions.
results = results.rename(columns={
    "contamination_budget": "budget",
    "unfiltered_test_f1": "unfiltered_f1"
})

candidates = candidates.rename(columns={
    "contamination_budget": "budget"
})


# Save figures in PNG and SVG formats.
def save_figure(fig, name):

    fig.tight_layout()

    for extension in ["png", "svg"]:
        fig.savefig(OUTPUT_DIR / f"{name}.{extension}", dpi=300, bbox_inches="tight", facecolor="white")

    plt.close(fig)

    print(f"Saved: {name}")


# Compare unfiltered and adaptive LOF performance
# across all three contamination methods.
def plot_defense_comparison():

    methods = {
        "random": "Random Injection",
        "similarity": "Similarity-Targeted Injection",
        "feature_noise": "Feature Noise"
    }

    # Create three plots with a shared vertical axis.
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), sharey=True)

    # Generate a comparison for each contamination method.
    for ax, (method, title) in zip(axes, methods.items()):

        # Select results for the current contamination method.
        data = results[results["method"] == method]

        # Calculate mean and standard deviation across seeds.
        summary = data.groupby("budget").agg(
            unfiltered_mean=("unfiltered_f1", "mean"),
            unfiltered_std=("unfiltered_f1", "std"),
            adaptive_mean=("test_f1", "mean"),
            adaptive_std=("test_f1", "std")
        )

        x = np.arange(len(summary))
        width = 0.35

        # Plot unfiltered LOF performance.
        ax.bar(x - width / 2, summary["unfiltered_mean"], width, yerr=summary["unfiltered_std"], capsize=3, color=RED, label="Unfiltered LOF")

        # Plot adaptive LOF performance.
        ax.bar(x + width / 2, summary["adaptive_mean"], width, yerr=summary["adaptive_std"], capsize=3, color=BLUE, label="Adaptive LOF")

        # Generate contamination budget labels.
        tick_labels = []

        for budget in summary.index:
            tick_labels.append(f"{budget:.0%}")

        # Configure subplot formatting.
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(tick_labels)

        ax.set_xlabel("Contamination Budget")
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", alpha=0.2)

    # Configure shared labels and legend.
    axes[0].set_ylabel("Mean Test F1 Score")
    axes[0].legend()

    fig.suptitle("SWaT: Effectiveness of Adaptive Preprocessing", fontsize=22, fontweight="bold")

    save_figure(fig, "defense_comparison")


# Compare validation F1-scores across candidate removal percentages.
# Identify the removal percentage with the highest mean F1-score.
def plot_filtering_optimization():

    # Select experiments with 10% random injection.
    data = candidates[(candidates["method"] == "random") & np.isclose(candidates["budget"], 0.10)]

    # Calculate mean validation F1 for each removal percentage.
    summary = data.groupby("removal_budget")["selection_f1"].mean()

    x = summary.index.to_numpy() * 100
    y = summary.to_numpy()

    # Identify the highest mean validation F1-score.
    best_index = np.argmax(y)

    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot validation F1 across removal percentages.
    ax.plot(x, y, color=BLUE, marker="o", linewidth=2.5, markersize=7)

    # Highlight the best removal percentage.
    ax.scatter(x[best_index], y[best_index], color=RED, s=140, zorder=5, label="Best mean validation F1")

    ax.axvline(x[best_index], color=RED, linestyle="--", alpha=0.6)

    # Display the best removal percentage and F1-score.
    ax.annotate(f"Best removal: {x[best_index]:.0f}%\nF1: {y[best_index]:.3f}", xy=(x[best_index], y[best_index]), xytext=(12, 20), textcoords="offset points")

    # Set chart title and axis labels.
    ax.set_title("SWaT: Effect of Filtering Percentage\n10% Random Injection")

    ax.set_xlabel("Training Data Removed (%)")
    ax.set_ylabel("Mean Validation F1 Score")

    # Configure the horizontal axis from 0% to 10%.
    ax.set_xticks(np.arange(0, 11, 1))
    ax.set_xlim(-0.5, 10.5)

    ax.set_ylim(0, 1)
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")

    save_figure(fig, "filtering_optimization")


# Compare contaminated and normal observations removed
# at each candidate removal percentage.
def plot_data_preservation():

    # Select experiments with 10% random injection.
    data = candidates[(candidates["method"] == "random") & np.isclose(candidates["budget"], 0.10)]

    # Calculate mean removal counts across seeds.
    summary = data.groupby("removal_budget").agg(
        contaminated=("contaminated_removed", "mean"),
        normal=("clean_removed", "mean")
    )

    x = np.arange(len(summary))

    fig, ax = plt.subplots(figsize=(11, 6))

    # Plot the number of injected attack observations removed.
    ax.bar(x, summary["contaminated"], color=RED, label="Injected attack observations removed")

    # Plot the number of normal observations removed.
    ax.bar(x, summary["normal"], bottom=summary["contaminated"], color=BLUE, label="Normal observations removed")

    # Generate removal percentage labels.
    tick_labels = []

    for budget in summary.index:
        tick_labels.append(f"{budget:.0%}")

    ax.set_xticks(x)
    ax.set_xticklabels(tick_labels)

    # Set chart title and axis labels.
    ax.set_title("SWaT: Contamination Removal vs. Normal Data Loss\n10% Random Injection")

    ax.set_xlabel("Filtering Percentage")
    ax.set_ylabel("Mean Number of Observations Removed")

    ax.grid(axis="y", alpha=0.2)
    ax.legend()

    save_figure(fig, "data_preservation")


# Visualize the mean selected removal percentage
# for each contamination method and budget.
def plot_selected_removal():

    # Exclude clean training conditions.
    data = results[results["budget"] > 0]

    # Calculate mean selected removal percentages across seeds.
    summary = data.pivot_table(index="method", columns="budget", values="selected_removal_budget", aggfunc="mean")

    # Set the order of contamination methods.
    summary = summary.reindex(["random", "similarity", "feature_noise"])

    fig, ax = plt.subplots(figsize=(9, 5))

    # Convert removal budgets into percentages.
    values = summary.to_numpy() * 100

    # Create the heatmap.
    image = ax.imshow(values, cmap="Blues", vmin=0, vmax=10, aspect="auto")

    # Display the mean removal percentage in each cell.
    for i in range(values.shape[0]):

        for j in range(values.shape[1]):

            value = values[i, j]

            # Select text color based on the background.
            if value >= 5:
                text_color = "white"

            else:
                text_color = BLUE

            ax.text(j, i, f"{value:.2f}%", ha="center", va="center", color=text_color, fontweight="bold")

    # Generate contamination budget labels.
    tick_labels = []

    for budget in summary.columns:
        tick_labels.append(f"{budget:.0%}")

    ax.set_xticks(range(len(summary.columns)))
    ax.set_xticklabels(tick_labels)

    # Set contamination method labels.
    ax.set_yticks(range(len(summary.index)))
    ax.set_yticklabels(["Random Injection", "Similarity-Targeted", "Feature Noise"])

    # Set chart title and axis label.
    ax.set_xlabel("Contamination Budget")
    ax.set_title("SWaT: Adaptively Selected Removal Percentages")

    # Add a color scale for removal percentages.
    fig.colorbar(image, ax=ax, label="Mean Removal (%)")

    save_figure(fig, "adaptive_removal_heatmap")


# Generate all experimental result figures.
if __name__ == "__main__":

    plot_defense_comparison()
    plot_filtering_optimization()
    plot_data_preservation()
    plot_selected_removal()

    print("All figures generated successfully.")