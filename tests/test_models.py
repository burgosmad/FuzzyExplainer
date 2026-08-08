"""Tests for model creation and forward passes."""

import torch
import sys
sys.path.insert(0, "..")

from src.models.cnn_model import create_cnn_model
from src.models.transformer_model import MiniViT
from src.fuzzy.membership import FuzzyMembership


def test_cnn_forward():
    """Test that CNN model produces correct output shape."""
    model = create_cnn_model("resnet18", num_classes=7, pretrained=False)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 7), f"Expected (1, 7), got {out.shape}"
    print("✓ CNN forward pass OK")


def test_transformer_forward():
    """Test that Transformer produces correct output shape."""
    model = MiniViT(num_classes=7)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1, 7), f"Expected (1, 7), got {out.shape}"
    print("✓ Transformer forward pass OK")


def test_transformer_with_attention():
    """Test transformer returns attention weights."""
    model = MiniViT(num_classes=7)
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        logits, attentions = model(x, return_attention=True)
    assert logits.shape == (1, 7)
    assert len(attentions) == 6  # 6 layers
    assert attentions[0].shape == (1, 3, 197, 197)  # (B, H, N+1, N+1)
    print("✓ Transformer attention output OK")


def test_fuzzy_membership():
    """Test fuzzy membership functions."""
    fm = FuzzyMembership()

    # Low importance
    mem = fm.importance_membership(0.0)
    assert mem["low"] > 0.5, f"Low importance should be high, got {mem}"

    # High importance
    mem = fm.importance_membership(1.0)
    assert mem["high"] > 0.5, f"High importance should be high, got {mem}"

    # Medium importance
    mem = fm.importance_membership(0.5)
    assert mem["medium"] > 0.5, f"Medium importance should be high, got {mem}"

    print("✓ Fuzzy membership functions OK")


if __name__ == "__main__":
    test_cnn_forward()
    test_transformer_forward()
    test_transformer_with_attention()
    test_fuzzy_membership()
    print("\n✅ All tests passed!")
