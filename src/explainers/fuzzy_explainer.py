"""FuzzyExplainer — explaining decisions using fuzzy membership functions."""

import numpy as np
from typing import Dict, List, Tuple
from src.fuzzy.membership import FuzzyMembership


class FuzzyExplainer:
    """
    Uses fuzzy membership functions to interpret CNN (Grad-CAM) and
    Transformer (Attention) explanation scores.

    Converts raw importance scores into linguistic labels:
    "low", "medium", "high" importance.
    """

    def __init__(self, n_regions: int = 10):
        """
        Args:
            n_regions: Number of spatial regions to divide the explanation into.
        """
        self.n_regions = n_regions
        self.fuzzy = FuzzyMembership()

    def explain_cnn(self, grad_cam_map: np.ndarray, image_shape: Tuple[int, int]) -> Dict:
        """
        Explain a CNN decision using fuzzy logic on Grad-CAM.

        Args:
            grad_cam_map: 2D Grad-CAM heatmap (H, W) with raw values.
            image_shape: Original image (H, W).

        Returns:
            Dictionary with fuzzy interpretation.
        """
        H, W = image_shape
        cam_resized = self._resize_to_image(grad_cam_map, H, W)

        # Divide into regions (e.g., a grid)
        regions = self._divide_into_regions(cam_resized)

        # Apply fuzzy membership to each region
        region_scores = {}
        for region_name, values in regions.items():
            mean_importance = float(np.mean(values))
            membership = self.fuzzy.importance_membership(mean_importance)
            region_scores[region_name] = {
                "raw_score": mean_importance,
                "fuzzy_membership": membership,
                "dominant_label": max(membership, key=membership.get),
            }

        # Global fuzzy summary
        all_values = cam_resized.flatten()
        global_membership = self.fuzzy.importance_membership(float(np.mean(all_values)))

        return {
            "type": "cnn_gradcam",
            "regions": region_scores,
            "global_fuzzy": global_membership,
            "dominant_label": max(global_membership, key=global_membership.get),
            "attention_concentration": self._compute_concentration(cam_resized),
        }

    def explain_transformer(self, attention_scores: np.ndarray, grid_shape: Tuple[int, int]) -> Dict:
        """
        Explain a Transformer decision using fuzzy logic on attention scores.

        Args:
            attention_scores: 1D array of CLS→patch attention scores (n_patches,).
            grid_shape: (n_patches_h, n_patches_w) to reshape attention into spatial grid.

        Returns:
            Dictionary with fuzzy interpretation.
        """
        n_h, n_w = grid_shape
        attn_2d = attention_scores.reshape(n_h, n_w)

        # Apply fuzzy membership
        region_scores = {}
        for i in range(n_h):
            for j in range(n_w):
                region_name = f"patch_{i}_{j}"
                val = float(attn_2d[i, j])
                membership = self.fuzzy.importance_membership(val)
                region_scores[region_name] = {
                    "raw_score": val,
                    "fuzzy_membership": membership,
                    "dominant_label": max(membership, key=membership.get),
                }

        # Global fuzzy summary
        global_membership = self.fuzzy.importance_membership(float(np.mean(attention_scores)))

        return {
            "type": "transformer_attention",
            "regions": region_scores,
            "global_fuzzy": global_membership,
            "dominant_label": max(global_membership, key=global_membership.get),
            "attention_concentration": self._compute_concentration(
                attention_scores.reshape(n_h, n_w)
            ),
        }

    def compare_models(self, cnn_explanation: Dict, transformer_explanation: Dict) -> Dict:
        """
        Compare CNN and Transformer explanations using fuzzy logic.

        Returns a comparison highlighting which regions each model
        considered important.
        """
        cnn_label = cnn_explanation["dominant_label"]
        transformer_label = transformer_explanation["dominant_label"]

        cnn_conc = cnn_explanation["attention_concentration"]
        transformer_conc = transformer_explanation["attention_concentration"]

        # Fuzzy agreement score
        agreement = 1.0 - abs(cnn_conc - transformer_conc)

        return {
            "cnn_dominant_focus": cnn_label,
            "transformer_dominant_focus": transformer_label,
            "cnn_concentration": cnn_conc,
            "transformer_concentration": transformer_conc,
            "fuzzy_agreement": float(agreement),
            "interpretation": self._interpret_comparison(
                cnn_label, transformer_label, cnn_conc, transformer_conc
            ),
        }

    @staticmethod
    def _resize_to_image(map_2d: np.ndarray, H: int, W: int) -> np.ndarray:
        """Resize a 2D map to image dimensions using interpolation."""
        from skimage.transform import resize
        return resize(map_2d, (H, W), mode="reflect", anti_aliasing=True)

    def _divide_into_regions(self, map_2d: np.ndarray) -> Dict[str, np.ndarray]:
        """Divide a 2D map into semantic regions (top, bottom, left, right, center)."""
        H, W = map_2d.shape

        regions = {
            "top": map_2d[:H // 2, :],
            "bottom": map_2d[H // 2:, :],
            "left": map_2d[:, :W // 2],
            "right": map_2d[:, W // 2:],
            "center": map_2d[H // 4:3 * H // 4, W // 4:3 * W // 4],
        }
        return regions

    @staticmethod
    def _compute_concentration(map_2d: np.ndarray) -> float:
        """
        Compute how concentrated the attention/importance is.
        Higher values = more focused on a small area.
        Uses entropy-based measure.
        """
        flat = map_2d.flatten()
        flat = flat / (flat.sum() + 1e-8)
        entropy = -np.sum(flat * np.log(flat + 1e-8))
        max_entropy = np.log(len(flat))
        # Normalize: 0 = fully concentrated, 1 = fully diffuse
        concentration = 1.0 - (entropy / max_entropy)
        return float(concentration)

    @staticmethod
    def _interpret_comparison(cnn_label: str, tf_label: str,
                               cnn_conc: float, tf_conc: float) -> str:
        """Generate a human-readable comparison."""
        lines = []
        lines.append(f"CNN dominant focus: {cnn_label}")

        if tf_conc > cnn_conc:
            lines.append("Transformer attention is MORE concentrated than CNN Grad-CAM.")
        elif cnn_conc > tf_conc:
            lines.append("CNN Grad-CAM is MORE concentrated than Transformer attention.")
        else:
            lines.append("CNN and Transformer have similar concentration.")

        if cnn_label == tf_label:
            lines.append("Both models agree on the overall level of feature importance.")
        else:
            lines.append(
                f"The models differ: CNN finds features {cnn_label}, "
                f"Transformer finds them {tf_label}."
            )

        return " | ".join(lines)
