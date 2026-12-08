"""
Adaptive defense performance comparison.

Compare unfiltered LOF, original adaptive filtering, and expanded
adaptive filtering under random training-time contamination.

Error bars represent the standard deviation across random seeds.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


# Project directories
ROOT_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = ROOT_DIR / "results"
OUTPUT_DIR = RESULTS_DIR / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load experimental results.
original = pd.read_csv(RESULTS_DIR / "adaptive_defense" / "adaptive_results.csv")
expanded = pd.read_csv(RESULTS_DIR / "full_adaptive_defense" / "adaptive_results.csv")


# Select random injection experiments.
original = original[original["method"] == "random"]
expanded = expanded[expanded["method"] == "random"]


# Calculate mean and standard deviation for the original defense.
original_summary = original.groupby("contamination_budget").agg(
    mean_f1=("test_f1", "mean"),
    std_f1=("test_f1", "std")
)


# Calculate mean and standard deviation for the expanded defense.
expanded_summary = expanded.groupby("contamination_budget").agg(
    mean_f1=("test_f1", "mean"),
    std_f1=("test_f1", "std"),
    unfiltered_mean=("unfiltered_test_f1", "mean"),
    unfiltered_std=("unfiltered_test_f1", "std")
)


# Verify that both experiments contain the same contamination budgets.
assert original_summary.index.equals(expanded_summary.index), "Contamination budgets do not match"


# Convert contamination budgets to percentages.
x = expanded_summary.index.to_numpy() * 100


# University of Arizona colors
BLUE = "#0C234B"
RED = "#AB0520"
GRAY = "#64748B"


# Create the figure.
fig, ax = plt.subplots(figsize=(10, 5.5))


# Plot unfiltered LOF performance.
ax.errorbar(x, expanded_summary["unfiltered_mean"], yerr=expanded_summary["unfiltered_std"], color=GRAY, linestyle="--", marker="o", linewidth=2.5, markersize=7, capsize=4, label="Unfiltered LOF")


# Plot original adaptive defense performance.
ax.errorbar(x, original_summary["mean_f1"], yerr=original_summary["std_f1"], color=RED, linestyle="--", marker="o", linewidth=2.5, markersize=7, capsize=4, label="Original defense (0–5% removal)")


# Plot expanded adaptive defense performance.
ax.errorbar(x, expanded_summary["mean_f1"], yerr=expanded_summary["std_f1"], color=BLUE, linestyle="-", marker="o", linewidth=2.5, markersize=7, capsize=4, label="Expanded defense (0–10% removal)")


# Set the chart title and axis labels.
ax.set_title("SWaT: Defense Performance Under Random Injection", fontsize=18, fontweight="bold", pad=15)

ax.set_xlabel("Contamination Budget (%)", fontsize=14)
ax.set_ylabel("Mean Test F1", fontsize=14)


# Set axis limits and tick formatting.
ax.set_xticks(x)
ax.set_ylim(0, 1.05)
ax.tick_params(axis="both", labelsize=12)


# Format grid lines and chart borders.
ax.grid(axis="y", alpha=0.2)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)


# Configure the chart legend.
ax.legend(loc="lower left", fontsize=11, frameon=True)

fig.tight_layout()


# Save the figure as a high-resolution PNG.
fig.savefig(OUTPUT_DIR / "defense_performance.png", dpi=300, bbox_inches="tight", facecolor="white")


# Save the figure as a scalable vector graphic.
fig.savefig(OUTPUT_DIR / "defense_performance.svg", bbox_inches="tight", facecolor="white")

plt.close(fig)


# Create a summary of mean test F1-scores.
summary = pd.DataFrame({
    "Unfiltered LOF": expanded_summary["unfiltered_mean"],
    "Original Defense": original_summary["mean_f1"],
    "Expanded Defense": expanded_summary["mean_f1"]
})

summary.index = x
summary.index.name = "Contamination (%)"


# Print experimental results.
print("\nMean Test F1 Results:")
print(summary.round(4))

print(f"\nFigures saved to: {OUTPUT_DIR}")