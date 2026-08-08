"""Grad-CAM implementation for CNN explanation."""

import torch
import torch.nn.functional as F
import numpy as np


class GradCAM:
    """
    Grad-CAM: Gradient-weighted Class Activation Mapping.

    Produces a coarse localization map highlighting important regions
    in the input image for a given class prediction.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        """
        Args:
            model: CNN model.
            target_layer: The last convolutional layer (e.g., model.layer4 in ResNet).
        """
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        """Register forward/backward hooks to capture activations and gradients."""

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, x: torch.Tensor, class_idx: int = None) -> np.ndarray:
        """
        Generate a Grad-CAM heatmap for the input.

        Args:
            x: Input tensor (1, C, H, W).
            class_idx: Target class index. If None, uses the predicted class.

        Returns:
            Heatmap as a numpy array (H, W) in [0, 1].
        """
        # Forward
        logits = self.model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        # Backward
        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, class_idx] = 1
        logits.backward(gradient=one_hot, retain_graph=True)

        # Global average pooling of gradients
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # Weighted combination of activations
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # (1, 1, H, W)
        cam = F.relu(cam)  # Only positive contributions

        # Resize to input size
        cam = F.interpolate(
            cam, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        cam = cam.squeeze().cpu().numpy()

        # Normalize to [0, 1]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def get_raw_scores(self, x: torch.Tensor, class_idx: int = None) -> np.ndarray:
        """
        Get raw (unnormalized) CAM values before ReLU and normalization.
        Useful for fuzzy logic processing.

        Returns:
            Raw CAM values (H, W).
        """
        logits = self.model(x)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(logits)
        one_hot[0, class_idx] = 1
        logits.backward(gradient=one_hot, retain_graph=True)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)

        cam = F.interpolate(
            cam, size=x.shape[2:], mode="bilinear", align_corners=False
        )
        return cam.squeeze().cpu().numpy()
