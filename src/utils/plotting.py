"""Matplotlib figure helpers. Every function saves to disk and closes the figure."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils.common import ensure_dir


def _save(fig, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_history(history: pd.DataFrame, path: str | Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, metric, title in zip(axes, ["accuracy", "loss"], ["Accuracy", "Loss"]):
        ax.plot(history[metric], label=f"Train {title}", linewidth=2)
        ax.plot(history[f"val_{metric}"], label=f"Val {title}", linewidth=2)
        ax.set_title(f"Training and validation {title.lower()}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.tight_layout()
    _save(fig, path)


def plot_confusion_matrix(cm: np.ndarray, class_names: Sequence[str], path: str | Path,
                          normalize: bool = False) -> None:
    data = cm.astype("float") / np.maximum(cm.sum(axis=1, keepdims=True), 1) if normalize else cm
    fig, ax = plt.subplots(figsize=(7.5, 7))
    im = ax.imshow(data, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks, class_names, rotation=45, ha="right")
    ax.set_yticks(ticks, class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Normalized confusion matrix" if normalize else "Confusion matrix")
    thresh = data.max() / 2.0 if data.size else 0
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            txt = f"{data[i, j]:.2f}" if normalize else f"{int(data[i, j])}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if data[i, j] > thresh else "black")
    fig.tight_layout()
    _save(fig, path)


def plot_class_distribution(counts: pd.DataFrame, path: str | Path) -> None:
    """`counts`: index = class name, columns = split names."""
    ax = counts.plot(kind="bar", stacked=True, figsize=(9, 4.5), rot=30)
    ax.set_ylabel("Images")
    ax.set_title("Class distribution per split")
    fig = ax.get_figure()
    fig.tight_layout()
    _save(fig, path)


def save_gradcam_grid(rows: list, path: str | Path) -> None:
    """`rows`: list of dicts with keys image, heatmap, overlay, true, pred, confidence."""
    n = len(rows)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.2 * n), squeeze=False)
    for r, row in enumerate(rows):
        axes[r, 0].imshow(row["image"])
        axes[r, 0].set_title(f"True: {row['true']}")
        axes[r, 1].imshow(row["heatmap"], cmap="jet")
        axes[r, 1].set_title("Grad-CAM")
        axes[r, 2].imshow(row["overlay"])
        ok = row["true"] == row["pred"]
        axes[r, 2].set_title(f"Pred: {row['pred']}\n{row['confidence']:.1%}",
                             color="green" if ok else "red")
        for c in range(3):
            axes[r, c].axis("off")
    fig.tight_layout()
    _save(fig, path)
