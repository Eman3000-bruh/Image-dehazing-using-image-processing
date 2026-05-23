"""
Visualisation helpers for displaying pipeline results.
"""

from __future__ import annotations

import cv2
import matplotlib.pyplot as plt
import numpy as np


def _bgr_to_rgb(image: np.ndarray) -> np.ndarray:
    """Convert a BGR image to RGB for matplotlib display."""
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def show_comparison(
    before: np.ndarray,
    after: np.ndarray,
    title_before: str = "Before",
    title_after: str = "After",
    figsize: tuple[int, int] = (12, 5),
) -> plt.Figure:
    """
    Display a side-by-side before/after comparison.

    Parameters
    ----------
    before, after : np.ndarray
        BGR images to compare.
    title_before, title_after : str
        Subplot titles.
    figsize : tuple
        Matplotlib figure size.

    Returns
    -------
    plt.Figure
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize, facecolor="white")
    axes[0].imshow(_bgr_to_rgb(before))
    axes[0].set_title(title_before, fontsize=13)
    axes[0].axis("off")
    axes[1].imshow(_bgr_to_rgb(after))
    axes[1].set_title(title_after, fontsize=13)
    axes[1].axis("off")
    plt.tight_layout()
    return fig


def show_pipeline(
    stages: dict[str, np.ndarray],
    figsize: tuple[int, int] = (20, 5),
) -> plt.Figure:
    """
    Display all pipeline stages in a single row.

    Parameters
    ----------
    stages : dict
        Ordered dict of ``{stage_name: bgr_image}`` as returned by
        :func:`~enhance.pipeline.run_pipeline`.
    figsize : tuple
        Matplotlib figure size.

    Returns
    -------
    plt.Figure
    """
    n = len(stages)
    fig, axes = plt.subplots(1, n, figsize=figsize, facecolor="white")
    for ax, (name, img) in zip(axes, stages.items()):
        ax.imshow(_bgr_to_rgb(img))
        ax.set_title(name.capitalize(), fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    return fig


def save_result(image: np.ndarray, output_path: str) -> None:
    """
    Save a BGR image to disk.

    Parameters
    ----------
    image : np.ndarray
        BGR image to save.
    output_path : str
        Destination file path (extension determines format).
    """
    cv2.imwrite(output_path, image)
    print(f"Saved → {output_path}")
