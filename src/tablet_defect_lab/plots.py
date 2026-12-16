"""Figures: confusion matrix, sample images and misclassified test images.

Pick the Matplotlib backend before importing this module (the CLI uses "Agg"
unless --show is given).
"""
import os

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image

from .constants import CLASSES, IMAGE_EXTENSIONS


def _finish(fig, path, show, dpi):
    fig.savefig(path, dpi=dpi)
    if show:
        plt.show()
    plt.close(fig)
    print("Saved:", path)


def save_confusion_matrix(cm, img_size, macro_f1, path, show=False):
    fig = plt.figure(figsize=(7, 5.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASSES, yticklabels=CLASSES)
    plt.title(f"Confusion matrix ({img_size}x{img_size}) - Macro F1: {macro_f1:.2f}")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.tight_layout()
    _finish(fig, path, show, dpi=150)


def save_sample_grid(data_dir, path, per_class=6, show=False):
    """One row per class, ``per_class`` images each."""
    fig, axes = plt.subplots(len(CLASSES), per_class, figsize=(per_class * 1.6, len(CLASSES) * 1.75))
    for r, c in enumerate(CLASSES):
        d = os.path.join(data_dir, c)
        names = sorted(n for n in os.listdir(d) if n.lower().endswith(IMAGE_EXTENSIONS))
        for k in range(per_class):
            ax = axes[r, k]
            ax.axis("off")
            if k < len(names):
                ax.imshow(Image.open(os.path.join(d, names[k])).convert("RGB"))
        axes[r, 0].text(-0.08, 0.5, c, transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=11, fontweight="bold")
    fig.suptitle("Sample images from the dataset", fontsize=13)
    fig.tight_layout(rect=(0.12, 0, 1, 0.96))
    _finish(fig, path, show, dpi=120)


def save_misclassified(X, y_true, y_pred, img_size, path, max_show=20, show=False):
    """Grid of misclassified test images with their true and predicted classes."""
    wrong = np.flatnonzero(y_true != y_pred)
    if len(wrong) == 0:
        fig, ax = plt.subplots(figsize=(6, 2))
        ax.axis("off")
        ax.text(0.5, 0.5,
                f"{img_size}x{img_size}: all test images classified correctly ({len(y_true)}/{len(y_true)})",
                ha="center", va="center", fontsize=11)
    else:
        shown = wrong[:max_show]
        cols = min(5, len(shown))
        rows = int(np.ceil(len(shown) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.4, rows * 2.7), squeeze=False)
        for ax in axes.ravel():
            ax.axis("off")
        for ax, i in zip(axes.ravel(), shown):
            ax.imshow(X[i].astype(np.uint8))
            ax.set_title(f"True: {CLASSES[y_true[i]]}\nPredicted: {CLASSES[y_pred[i]]}",
                         fontsize=9, color="#b00020")
        fig.suptitle(f"Misclassified ({img_size}x{img_size}): {len(wrong)} / {len(y_true)} test images"
                     + (f" (first {max_show})" if len(wrong) > max_show else ""), fontsize=12)
    fig.tight_layout()
    _finish(fig, path, show, dpi=120)
