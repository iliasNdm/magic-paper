"""Graphiques : courbes d'entrainement et matrice de confusion."""
from __future__ import annotations

import json
import os
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import CLASSES, REPORTS_DIR, pretty

# palette sobre, lisible en noir et blanc comme en couleur
BLUE = "#2f6fb0"
ORANGE = "#d8762a"
GRID = "#d9dde2"


def _style(ax) -> None:
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#8d949c")


def plot_history(history: Dict[str, List[float]],
                 path: Optional[str] = None) -> str:
    """Deux panneaux : perte et exactitude, train vs validation."""
    path = path or os.path.join(REPORTS_DIR, "training_curves.png")
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)

    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color=BLUE, lw=2, label="train")
    ax.plot(epochs, history["val_loss"], color=ORANGE, lw=2, label="validation")
    ax.set_xlabel("epoque")
    ax.set_ylabel("perte (entropie croisee)")
    ax.set_title("Perte")
    ax.legend(frameon=False)
    _style(ax)

    ax = axes[1]
    ax.plot(epochs, 100 * np.array(history["train_acc"]), color=BLUE, lw=2,
            label="train")
    ax.plot(epochs, 100 * np.array(history["val_acc"]), color=ORANGE, lw=2,
            label="validation")
    best = float(np.max(history["val_acc"])) * 100
    best_e = int(np.argmax(history["val_acc"])) + 1
    ax.axhline(best, color=ORANGE, lw=0.9, ls="--", alpha=0.6)
    ax.annotate(f"meilleure validation : {best:.2f} % (epoque {best_e})",
                xy=(best_e, best), xytext=(0.35, 0.12),
                textcoords="axes fraction", fontsize=9, color="#444")
    ax.set_xlabel("epoque")
    ax.set_ylabel("exactitude (%)")
    ax.set_title("Exactitude")
    ax.legend(frameon=False, loc="lower right")
    _style(ax)

    fig.suptitle("Magic Paper - entrainement du CNN 16 classes", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def confusion_matrix(y_true: Sequence[int], y_pred: Sequence[int],
                     n: int = len(CLASSES)) -> np.ndarray:
    m = np.zeros((n, n), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        m[int(t), int(p)] += 1
    return m


def plot_confusion(matrix: np.ndarray, path: Optional[str] = None,
                   normalize: bool = True, title: str = "") -> str:
    path = path or os.path.join(REPORTS_DIR, "confusion_matrix.png")
    labels = [pretty(c) for c in CLASSES]
    m = matrix.astype(np.float64)
    if normalize:
        row = m.sum(axis=1, keepdims=True)
        shown = np.divide(m, np.maximum(row, 1)) * 100
    else:
        shown = m

    fig, ax = plt.subplots(figsize=(7.6, 6.6), dpi=140)
    im = ax.imshow(shown, cmap="Blues", vmin=0, vmax=100 if normalize else None)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("prediction")
    ax.set_ylabel("verite")
    ax.set_title(title or ("Matrice de confusion (%, par ligne)"
                           if normalize else "Matrice de confusion"))
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = shown[i, j]
            if v <= 0.05:
                continue
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 55 else "#333")
    fig.colorbar(im, ax=ax, shrink=0.85,
                 label="% de la classe" if normalize else "nombre")
    ax.set_xticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def plot_per_class_accuracy(matrix: np.ndarray,
                            path: Optional[str] = None) -> str:
    path = path or os.path.join(REPORTS_DIR, "per_class_accuracy.png")
    total = matrix.sum(axis=1)
    acc = np.divide(np.diag(matrix), np.maximum(total, 1)) * 100
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=140)
    colors = [BLUE if a >= 95 else ORANGE for a in acc]
    ax.bar([pretty(c) for c in CLASSES], acc, color=colors)
    ax.set_ylim(0, 102)
    ax.set_ylabel("exactitude (%)")
    ax.set_title("Exactitude par classe (validation)")
    for i, a in enumerate(acc):
        ax.text(i, a + 1, f"{a:.0f}", ha="center", fontsize=8, color="#444")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def save_history(history: Dict[str, List[float]], path: Optional[str] = None
                 ) -> str:
    path = path or os.path.join(REPORTS_DIR, "history.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(history, fh, indent=2)
    return path
