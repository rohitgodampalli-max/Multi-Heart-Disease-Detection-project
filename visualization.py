"""Matplotlib and Seaborn visualization helpers for Heart Disease Detection."""

from typing import Dict, List

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve
from sklearn.tree import plot_tree

matplotlib.use("Agg")
sns.set_theme(style="whitegrid", palette="muted")


def plot_target_distribution(
    df: pd.DataFrame,
    target_col: str = "target",
    labels: tuple[str, str] = ("Negative (0)", "Positive (1)"),
) -> plt.Figure:
    """Create a count plot comparing negative vs positive class records."""
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df[target_col].value_counts().sort_index()
    colors = ["#2b8a3e", "#c92a2a"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    bars = ax.bar(list(labels), values, color=colors, width=0.55)
    ax.set_title("Class Distribution in Dataset", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Patients")
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + max(values) * 0.02,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylim(0, max(values) * 1.18)
    fig.tight_layout()
    return fig


def plot_feature_by_target(
    df: pd.DataFrame, feature: str, target_col: str = "target"
) -> plt.Figure:
    """Plot distribution of a numeric feature split by target class."""
    fig, ax = plt.subplots(figsize=(7, 4))
    plot_df = df[[feature, target_col]].dropna().copy()
    plot_df["Outcome"] = plot_df[target_col].map({0: "Negative (0)", 1: "Positive (1)"})
    sns.histplot(
        data=plot_df,
        x=feature,
        hue="Outcome",
        kde=True,
        element="step",
        palette={"Negative (0)": "#2b8a3e", "Positive (1)": "#c92a2a"},
        ax=ax,
    )
    ax.set_title(f"{feature} Distribution by Outcome", fontsize=12, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame, columns: List[str] | None = None
) -> plt.Figure:
    """Plot a Pearson correlation heatmap across selected clinical columns."""
    fig, ax = plt.subplots(figsize=(10, 7))
    cols = columns or [col for col in df.columns if col not in {"num", "severity_grade"}]
    cols = [c for c in cols if c in df.columns]
    corr = df[cols].corr(numeric_only=True)
    annot_size = 7 if len(cols) > 15 else 8
    sns.heatmap(
        corr,
        annot=len(cols) <= 18,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        linewidths=0.4,
        annot_kws={"size": annot_size},
        ax=ax,
    )
    ax.set_title("Clinical Feature Correlation Matrix", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_model_comparison(metrics_list: List[Dict]) -> plt.Figure:
    """Create a grouped bar chart comparing Accuracy, F1, and ROC-AUC across models."""
    df = pd.DataFrame(metrics_list)
    melted = df.melt(
        id_vars=["model"],
        value_vars=["accuracy", "f1_score", "roc_auc"],
        var_name="Metric",
        value_name="Score",
    )
    metric_names = {
        "accuracy": "Accuracy",
        "f1_score": "F1 Score",
        "roc_auc": "ROC-AUC",
    }
    melted["Metric"] = melted["Metric"].map(metric_names)

    fig, ax = plt.subplots(figsize=(9, 4.8))
    sns.barplot(data=melted, x="model", y="Score", hue="Metric", ax=ax, palette="Set2")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison on Held-Out Test Set", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=12)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
    fig.tight_layout()
    return fig


def plot_roc_curves(roc_data: Dict[str, Dict[str, List[float]]]) -> plt.Figure:
    """Plot overlaid ROC curves for all evaluated models."""
    fig, ax = plt.subplots(figsize=(7, 5))
    for model_name, curve in roc_data.items():
        ax.plot(
            curve["fpr"],
            curve["tpr"],
            linewidth=2,
            label=f"{model_name} (AUC = {curve['auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves (Test Set)", fontsize=12, fontweight="bold")
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    return fig


def plot_confusion_matrices(confusion_matrices: Dict[str, List[List[int]]]) -> plt.Figure:
    """Render confusion matrices for all trained models in a 2x2 grid."""
    n_models = len(confusion_matrices)
    cols = 2
    rows = int(np.ceil(n_models / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(9, 4 * rows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (model_name, cm) in enumerate(confusion_matrices.items()):
        disp = ConfusionMatrixDisplay(
            confusion_matrix=np.array(cm),
            display_labels=["No Disease", "Disease"],
        )
        disp.plot(ax=axes_flat[idx], cmap="Blues", colorbar=False)
        axes_flat[idx].set_title(model_name, fontsize=11, fontweight="bold")
        axes_flat[idx].grid(False)

    for j in range(idx + 1, len(axes_flat)):
        axes_flat[j].axis("off")

    fig.tight_layout()
    return fig


def plot_decision_tree_diagram(tree_pipeline) -> plt.Figure:
    """Plot the trained Decision Tree classifier up to depth 3 for interpretability."""
    preprocessor = tree_pipeline.named_steps["preprocessor"]
    classifier = tree_pipeline.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()

    fig, ax = plt.subplots(figsize=(18, 9))
    plot_tree(
        classifier,
        feature_names=feature_names,
        class_names=["No Disease", "Heart Disease"],
        filled=True,
        rounded=True,
        max_depth=3,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Decision Tree Rules (Top Levels)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_severity_distribution(df: pd.DataFrame) -> plt.Figure:
    """Plot counts of UCI angiographic CAD severity grades (0, 1, 2, 3-4)."""
    fig, ax = plt.subplots(figsize=(6.5, 4))
    counts = df["severity_grade"].value_counts().sort_index()
    labels = ["Stage 0\n(No CAD)", "Stage 1\n(Mild)", "Stage 2\n(Moderate)", "Stage 3–4\n(Severe)"]
    colors = ["#2b8a3e", "#f59f00", "#f76707", "#c92a2a"]
    values = [int(counts.get(i, 0)) for i in range(4)]
    bars = ax.bar(labels, values, color=colors, width=0.58)
    ax.set_title("Angiographic CAD Severity Grades", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Patients")
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            height + 2,
            f"{int(height)}",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_ylim(0, max(values) * 1.18)
    fig.tight_layout()
    return fig


def plot_feature_contributions(contributions: List[Dict]) -> plt.Figure:
    """Plot per-patient top feature contributions (percentage point shift vs cohort baseline)."""
    ordered = list(reversed(contributions))
    labels = [item["label"] for item in ordered]
    impacts = [item["impact_pct"] for item in ordered]
    colors = ["#c92a2a" if val > 0 else "#2b8a3e" for val in impacts]

    fig, ax = plt.subplots(figsize=(7.5, max(3.2, 0.52 * len(labels) + 1.0)))
    bars = ax.barh(labels, impacts, color=colors, height=0.6)
    ax.axvline(0, color="#475569", linewidth=1)
    ax.set_xlabel("Probability Shift vs. Cohort Baseline (% points)")
    ax.set_title("Top Model-Driven Contributing Factors", fontsize=11.5, fontweight="bold")
    for bar, val in zip(bars, impacts):
        offset = 0.4 if val >= 0 else -0.4
        ha = "left" if val >= 0 else "right"
        ax.text(
            val + offset,
            bar.get_y() + bar.get_height() / 2.0,
            f"{val:+.1f}%",
            va="center",
            ha=ha,
            fontsize=8.5,
            fontweight="bold",
        )
    max_abs = max([abs(v) for v in impacts] + [5.0])
    ax.set_xlim(-max_abs * 1.28, max_abs * 1.28)
    fig.tight_layout()
    return fig
