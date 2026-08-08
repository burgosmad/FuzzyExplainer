"""Fuzzy membership functions for interpretability scoring."""

import numpy as np
from typing import Dict


class FuzzyMembership:
    """
    Fuzzy membership functions that convert raw importance scores
    into linguistic interpretable labels.

    Supports three linguistic terms:
        - "low": the feature/region had little to no influence
        - "medium": the feature/region had moderate influence
        - "high": the feature/region had strong influence
    """

    def __init__(self):
        # Membership function parameters (can be tuned)
        # These define the shape of triangular membership functions
        self.params = {
            "low":    {"a": -0.2, "b": 0.0, "c": 0.4},
            "medium": {"a": 0.2,  "b": 0.5, "c": 0.8},
            "high":   {"a": 0.6,  "b": 1.0, "c": 1.2},
        }

    def _triangular(self, x: float, a: float, b: float, c: float) -> float:
        """Triangular membership function."""
        if x <= a or x >= c:
            return 0.0
        if a < x <= b:
            return (x - a) / (b - a)
        if b < x < c:
            return (c - x) / (c - b)
        return 0.0

    def _trapezoidal(self, x: float, a: float, b: float, c: float, d: float) -> float:
        """Trapezoidal membership function."""
        if x <= a or x >= d:
            return 0.0
        if a < x <= b:
            return (x - a) / (b - a)
        if b < x <= c:
            return 1.0
        if c < x < d:
            return (d - x) / (d - c)
        return 0.0

    def _gaussian(self, x: float, mean: float, sigma: float) -> float:
        """Gaussian membership function."""
        return np.exp(-((x - mean) ** 2) / (2 * sigma ** 2))

    def importance_membership(self, value: float) -> Dict[str, float]:
        """
        Compute fuzzy membership degrees for a raw importance value.

        Args:
            value: Raw importance score (typically 0 to 1, but can exceed).

        Returns:
            Dictionary with membership degrees for each linguistic label.
            e.g., {"low": 0.0, "medium": 0.7, "high": 0.3}
        """
        value = float(np.clip(value, 0.0, 1.0))

        return {
            "low": self._triangular(value, **self.params["low"]),
            "medium": self._triangular(value, **self.params["medium"]),
            "high": self._triangular(value, **self.params["high"]),
        }

    def crisp_defuzzify(self, memberships: Dict[str, float]) -> float:
        """
        Defuzzify membership degrees back to a crisp value (centroid method).

        Args:
            memberships: Dict of {label: membership_degree}.

        Returns:
            Crisp value in [0, 1].
        """
        # Representative x values for each label
        representatives = {
            "low": 0.1,
            "medium": 0.5,
            "high": 0.9,
        }

        numerator = sum(memberships.get(l, 0.0) * representatives[l] for l in memberships)
        denominator = sum(memberships.values())

        if denominator == 0:
            return 0.0
        return numerator / denominator

    def linguistic_summary(self, values: np.ndarray) -> Dict[str, float]:
        """
        Generate a fuzzy linguistic summary of an array of importance values.

        Args:
            values: Array of raw importance scores.

        Returns:
            Dict with the average membership across all values.
        """
        total = {"low": 0.0, "medium": 0.0, "high": 0.0}
        n = len(values)

        for v in values:
            mem = self.importance_membership(v)
            for k in total:
                total[k] += mem[k]

        return {k: v / n for k, v in total.items()}
