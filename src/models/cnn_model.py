"""CNN model for emotion recognition."""

import torch
import torch.nn as nn
from torchvision import models


def create_cnn_model(
    model_name: str = "resnet18",
    num_classes: int = 7,
    pretrained: bool = True,
    freeze_backbone: bool = False,
) -> nn.Module:
    """
    Create a CNN model for emotion classification.

    Args:
        model_name: Name of the torchvision model (e.g., 'resnet18', 'resnet50').
        num_classes: Number of emotion classes.
        pretrained: Whether to use ImageNet pretrained weights.
        freeze_backbone: If True, freeze all layers except the classification head.

    Returns:
        PyTorch CNN model.
    """
    weights = "DEFAULT" if pretrained else None

    # Load model
    model = getattr(models, model_name)(weights=weights)

    # Replace classifier head
    if hasattr(model, "fc"):
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, num_classes),
        )
    elif hasattr(model, "classifier"):
        # For models like AlexNet, VGG
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif hasattr(model, "head"):
        # For newer torchvision models
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)

    # Freeze backbone if requested
    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False
        # Unfreeze the classifier head
        if hasattr(model, "fc"):
            for param in model.fc.parameters():
                param.requires_grad = True
        elif hasattr(model, "classifier"):
            for param in model.classifier.parameters():
                param.requires_grad = True

    return model


def get_cnn_intermediate_layer(model: nn.Module) -> nn.Module:
    """
    Get the last convolutional layer for Grad-CAM.

    Args:
        model: A CNN model from torchvision.

    Returns:
        The last convolutional layer module.
    """
    # Walk backwards to find the last Conv2d
    last_conv = None
    for module in reversed(list(model.modules())):
        if isinstance(module, nn.Conv2d):
            last_conv = module
            break

    if last_conv is None:
        raise ValueError("No Conv2d layer found in the model.")

    return last_conv
