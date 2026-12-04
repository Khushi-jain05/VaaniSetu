"""Matplotlib helpers for the evaluation report (static PNGs in reports/)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

# Validated categorical slots 1-3 (colour-blind safe as a set) + text inks.
SERIES = ["#257de0", "#f47230", "#00b894"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"

LANDMARK_NAMES = [
    "Wrist", "Thumb CMC", "Thumb MCP", "Thumb IP", "Thumb tip",
    "Index MCP", "Index PIP", "Index DIP", "Index tip",
    "Middle MCP", "Middle PIP", "Middle DIP", "Middle tip",
    "Ring MCP", "Ring PIP", "Ring DIP", "Ring tip",
    "Little MCP", "Little PIP", "Little DIP", "Little tip",
]

plt.rcParams.update({
    "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2,
    "ytick.color": TEXT_2, "text.color": TEXT, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "figure.dpi": 100,
})


def _style(ax, ygrid=True):
    ax.spines[["top", "right"]].set_visible(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def confusion_matrix_png(y_true, y_pred, labels, title, path):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, normalize="true", values_format=".2f",
        cmap="Blues", colorbar=False, ax=ax, xticks_rotation=45)
    ax.set_title(f"{title}\n(rows = true gesture, share of that gesture's test samples)")
    ax.set_xlabel("Predicted gesture")
    ax.set_ylabel("True gesture")
    _save(fig, path)


def sweep_png(df, x, line_by, panel_by, title, xlabel, path, xlog=False):
    """Mean CV macro-F1 against one hyper-parameter: one panel per feature mode,
    one line per value of `line_by` (max 3 lines, so colours stay distinguishable)."""
    panels = sorted(df[panel_by].unique())
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 3.8), sharey=True, squeeze=False)
    for ax, panel in zip(axes[0], panels):
        sub = df[df[panel_by] == panel]
        for i, (key, grp) in enumerate(sub.groupby(line_by, sort=False)):
            grp = grp.sort_values(x)
            ax.errorbar(grp[x], grp["mean_test_f1_macro"], yerr=grp["std_test_f1_macro"],
                        color=SERIES[i % 3], linewidth=2, marker="o", markersize=6,
                        capsize=3, label=str(key))
        ax.set_title(f"features = {panel}")
        ax.set_xlabel(xlabel)
        if xlog:
            ax.set_xscale("log")
        ax.set_xticks(sorted(sub[x].unique()))
        ax.set_xticklabels([str(v) for v in sorted(sub[x].unique())])
        _style(ax)
    axes[0][0].set_ylabel("Cross-validated macro F1")
    axes[0][-1].legend(title=line_by, loc="lower right")
    fig.suptitle(title, fontweight="bold", fontsize=11)
    _save(fig, path)


def landmark_importance_png(importances, path):
    """Random Forest importance summed over x, y, z for each of the 21 landmarks."""
    per_lm = np.asarray(importances).reshape(21, 3).sum(axis=1)
    order = np.argsort(per_lm)
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.barh(np.array(LANDMARK_NAMES)[order], per_lm[order], color=SERIES[0], height=0.7)
    ax.set_xlabel("Importance (sum of x, y, z)")
    ax.set_title("Which hand landmarks the Random Forest relies on")
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    _save(fig, path)


def threshold_png(curve, chosen, path):
    """Accuracy on accepted predictions and share of predictions accepted vs threshold.
    Both are proportions on the same 0-1 axis, so one y-axis is enough."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(curve["threshold"], curve["accuracy_on_accepted"], color=SERIES[0], linewidth=2,
            label="Accuracy on accepted predictions")
    ax.plot(curve["threshold"], curve["share_accepted"], color=SERIES[1], linewidth=2,
            label="Share of predictions accepted")
    ax.axvline(chosen, color=TEXT_2, linestyle="--", linewidth=1)
    ax.text(chosen + 0.01, 0.05, f"threshold {chosen:.2f}", color=TEXT_2, fontsize=8)
    ax.set_xlabel("Confidence threshold (below it the output is 'Unknown')")
    ax.set_ylabel("Proportion of test samples")
    ax.set_ylim(0, 1.02)
    ax.set_title("Confidence threshold trade-off (test set)")
    ax.legend(loc="lower left")
    _style(ax)
    _save(fig, path)


def model_comparison_png(table, path):
    """Test metrics for each model, grouped bars (models = series, max 3)."""
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    names = ["Accuracy", "Precision", "Recall", "F1"]
    x = np.arange(len(metrics))
    n = len(table)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (_, row) in enumerate(table.iterrows()):
        vals = [row[m] for m in metrics]
        bars = ax.bar(x + (i - (n - 1) / 2) * width, vals, width * 0.92,
                      color=SERIES[i % 3], label=row["model"])
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in vals], fontsize=7, color=TEXT_2, padding=2)
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score on unseen test data (macro average)")
    ax.set_title("Random Forest vs KNN")
    ax.legend(loc="lower right")
    _style(ax)
    _save(fig, path)
