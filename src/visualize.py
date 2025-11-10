"""Visualization for ensemble comparison."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os


def plot_comparison(results, save_path="output/comparison.png"):
    """Plot accuracy comparison bar chart."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    names = [r["name"] for r in results]
    accs = [r["accuracy"] for r in results]
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(names, accs, color=["#2196F3", "#4CAF50", "#FF9800", "#9C27B0"])
    ax.set_ylabel("Accuracy")
    ax.set_title("Ensemble Methods Comparison")
    ax.set_ylim(0.5, 1.0)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
