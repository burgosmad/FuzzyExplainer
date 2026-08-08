"""Visualization utilities for FuzzyExplainer."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from typing import Dict, Optional, List

# Try to import seaborn for better styling
try:
    import seaborn as sns
    sns.set_style("whitegrid")
except ImportError:
    pass

COLORS = {
    "low": "blue",
    "medium": "gold",
    "high": "red",
}


def plot_gradcam(
    image: np.ndarray,
    heatmap: np.ndarray,
    fuzzy_labels: Optional[Dict[str, str]] = None,
    save_path: Optional[str] = None,
    title: str = "Grad-CAM",
) -> plt.Figure:
    """
    Plot original image, Grad-CAM overlay, and fuzzy labels.

    Args:
        image: Original image (H, W, C) in [0, 255].
        heatmap: Grad-CAM heatmap (H, W) in [0, 1].
        fuzzy_labels: Optional dict of region → fuzzy label.
        save_path: Optional file path to save the figure.
        title: Plot title.

    Returns:
        Matplotlib figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Heatmap overlay
    axes[1].imshow(image)
    axes[1].imshow(heatmap, cmap="jet", alpha=0.5)
    axes[1].set_title("Grad-CAM")
    axes[1].axis("off")

    # Fuzzy labels
    ax = axes[2]
    ax.imshow(image)
    ax.set_title("Fuzzy Labels")
    ax.axis("off")

    if fuzzy_labels:
        H, W, _ = image.shape
        patches_list = []
        for region_name, label in fuzzy_labels.items():
            color = COLORS.get(label, "gray")
            patches_list.append(mpatches.Patch(color=color, label=f"{region_name}: {label}"))
        ax.legend(handles=patches_list, loc="lower center",
                  bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_attention(
    image: np.ndarray,
    attention_map: np.ndarray,
    patch_grid: tuple,
    fuzzy_labels: Optional[Dict[str, str]] = None,
    save_path: Optional[str] = None,
    title: str = "Transformer Attention",
) -> plt.Figure:
    """
    Plot original image, attention overlay, and fuzzy labels.

    Args:
        image: Original image (H, W, C).
        attention_map: 1D attention scores (n_patches,).
        patch_grid: (n_h, n_w) grid dimensions.
        fuzzy_labels: Optional dict of patch → fuzzy label.
        save_path: Optional save path.
        title: Plot title.

    Returns:
        Matplotlib figure.
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Original
    axes[0].imshow(image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Attention overlay
    attn_2d = attention_map.reshape(patch_grid)
    attn_resized = _resize_attention(attn_2d, image.shape[:2])

    axes[1].imshow(image)
    axes[1].imshow(attn_resized, cmap="viridis", alpha=0.5)
    axes[1].set_title("Attention Map")
    axes[1].axis("off")

    # Fuzzy
    ax = axes[2]
    ax.imshow(image)
    ax.set_title("Fuzzy Attention Labels")
    ax.axis("off")

    if fuzzy_labels:
        patches_list = []
        for region_name, label in fuzzy_labels.items():
            color = COLORS.get(label, "gray")
            patches_list.append(mpatches.Patch(color=color, label=f"{region_name}: {label}"))
        ax.legend(handles=patches_list, loc="lower center",
                  bbox_to_anchor=(0.5, -0.15), ncol=2, fontsize=9)

    plt.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_fuzzy_comparison(
    comparison: Dict,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """
    Plot a bar chart comparing CNN vs Transformer fuzzy explanations.

    Args:
        comparison: Output from FuzzyExplainer.compare_models().
        save_path: Optional save path.

    Returns:
        Matplotlib figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Concentration comparison
    ax = axes[0]
    models = ["CNN", "Transformer"]
    concentrations = [
        comparison["cnn_concentration"],
        comparison["transformer_concentration"],
    ]
    bars = ax.bar(models, concentrations, color=["steelblue", "coral"])
    ax.set_ylabel("Attention Concentration")
    ax.set_title("Concentration Comparison")
    ax.set_ylim(0, 1)
    for bar, val in zip(bars, concentrations):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.3f}", ha="center", va="bottom")

    # Dominant fuzzy label
    ax = axes[1]
    labels = ["low", "medium", "high"]
    cnn_vals = [1.0 if comparison["cnn_dominant_focus"] == l else 0.0 for l in labels]
    tf_vals = [1.0 if comparison["transformer_dominant_focus"] == l else 0.0 for l in labels]

    x = np.arange(len(labels))
    width = 0.35
    ax.bar(x - width / 2, cnn_vals, width, label="CNN", color="steelblue")
    ax.bar(x + width / 2, tf_vals, width, label="Transformer", color="coral")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Dominant Label")
    ax.set_title("Dominant Fuzzy Label")
    ax.legend()

    fig.suptitle(
        f"Fuzzy Agreement: {comparison['fuzzy_agreement']:.3f}\n"
        f"{comparison['interpretation']}",
        fontsize=11
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def _resize_attention(attn_2d: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Resize a 2D attention grid to target (H, W) using interpolation."""
    from skimage.transform import resize
    return resize(attn_2d, target_shape, mode="reflect", anti_aliasing=True)
