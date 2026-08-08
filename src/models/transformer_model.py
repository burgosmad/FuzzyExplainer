"""Vision Transformer model for emotion recognition."""

import torch
import torch.nn as nn


class PatchEmbedding(nn.Module):
    """Image to Patch Embedding (for a custom mini ViT)."""

    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_channels: int = 3, embed_dim: int = 192):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.n_patches = (img_size // patch_size) ** 2

        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                     # (B, E, H/P, W/P)
        x = x.flatten(2).transpose(1, 2)     # (B, N_patches, E)
        return x


class MultiHeadSelfAttention(nn.Module):
    """Multi-Head Self-Attention."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, E = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, N, D)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)          # (B, H, N, N) — attention weights
        x = (attn @ v).transpose(1, 2).reshape(B, N, E)
        x = self.proj(x)
        x = self.dropout(x)
        return x, attn


class TransformerBlock(nn.Module):
    """A single Transformer encoder block."""

    def __init__(self, embed_dim: int, num_heads: int,
                 mlp_ratio: float = 4.0, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        mlp_hidden = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_hidden, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, attn_weights = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, attn_weights


class MiniViT(nn.Module):
    """
    A compact Vision Transformer from scratch.
    Useful for understanding attention mechanisms on a smaller scale.
    """

    def __init__(
        self,
        img_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        num_classes: int = 7,
        embed_dim: int = 192,
        num_heads: int = 3,
        num_layers: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()

        self.patch_embed = PatchEmbedding(img_size, patch_size, in_channels, embed_dim)
        n_patches = self.patch_embed.n_patches

        # CLS token + positional embeddings
        self.cls_token = nn.Parameter(torch.randn(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.randn(1, n_patches + 1, embed_dim)
        )
        self.pos_drop = nn.Dropout(dropout)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init_module_weights)

    @staticmethod
    def _init_module_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """
        Forward pass.

        Args:
            x: Input tensor (B, C, H, W).
            return_attention: If True, returns attention weights from all layers.

        Returns:
            logits: (B, num_classes)
            Optionally, attention_weights: list of tensors per layer.
        """
        B = x.shape[0]
        x = self.patch_embed(x)                     # (B, N, E)

        cls_token = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)        # (B, N+1, E)
        x = self.pos_drop(x + self.pos_embed)

        all_attentions = []
        for block in self.blocks:
            x, attn = block(x)
            all_attentions.append(attn)              # attn: (B, H, N+1, N+1)

        x = self.norm(x)
        cls_out = x[:, 0]                            # CLS token
        logits = self.head(cls_out)

        if return_attention:
            return logits, all_attentions
        return logits


def _replace_classifier_head(model: nn.Module, num_classes: int) -> nn.Module:
    """
    Replace the classification head of a torchvision ViT with a new Linear.

    torchvision ViTs store the classifier in ``model.heads`` (an
    ``nn.Sequential`` whose last element is the ``nn.Linear``).  This helper
    also handles a few other common layouts for robustness.
    """
    heads = getattr(model, "heads", None)
    if heads is not None:
        # Layout: heads.head is the Linear
        if hasattr(heads, "head") and hasattr(heads.head, "in_features"):
            in_features = heads.head.in_features
            heads.head = nn.Linear(in_features, num_classes)
            return model
        # Layout: heads is an nn.Sequential ending with a Linear
        if isinstance(heads, nn.Sequential) and len(heads) > 0:
            last = heads[-1]
            if hasattr(last, "in_features"):
                heads[-1] = nn.Linear(last.in_features, num_classes)
                return model

    if hasattr(model, "fc") and hasattr(model.fc, "in_features"):
        in_features = model.fc.in_features
        model.fc = nn.Linear(in_features, num_classes)
        return model
    if hasattr(model, "head") and hasattr(model.head, "in_features"):
        in_features = model.head.in_features
        model.head = nn.Linear(in_features, num_classes)
        return model

    raise ValueError("Could not locate the classifier head to replace.")


def create_transformer_model(
    model_name: str = "custom",
    num_classes: int = 7,
    pretrained: bool = True,
    **kwargs,
) -> nn.Module:
    """
    Create a Transformer model for emotion classification.

    Args:
        model_name: 'custom' uses MiniViT (from scratch); torchvision ViT
            names such as 'vit_b_16', 'vit_b_32' or 'vit_l_16' load a
            (optionally ImageNet-pretrained) torchvision ViT.
        num_classes: Number of emotion classes.
        pretrained: Whether to use ImageNet pretrained weights
            (only for torchvision models).

    Returns:
        PyTorch Transformer model.
    """
    if model_name == "custom":
        return MiniViT(num_classes=num_classes, **kwargs)

    # Torchvision ViT models
    try:
        from torchvision.models import vit_b_16, vit_b_32, vit_l_16
    except ImportError:
        print("torchvision ViT models not available. Falling back to MiniViT.")
        return MiniViT(num_classes=num_classes, **kwargs)

    model_map = {
        "vit_b_16": vit_b_16,
        "vit_b_32": vit_b_32,
        "vit_l_16": vit_l_16,
    }

    # Legacy names that are not shipped in this torchvision version →
    # keep using the from-scratch MiniViT for backward compatibility.
    if model_name in ("vit_tiny", "vit_small",
                      "vit_tiny_patch16_224", "vit_small_patch16_224"):
        print(f"Model '{model_name}' not available in torchvision; "
              "using MiniViT instead.")
        return MiniViT(num_classes=num_classes, **kwargs)

    if model_name not in model_map:
        raise ValueError(
            f"Unknown model: {model_name}. Use 'custom' or one of "
            f"{list(model_map)}."
        )

    weights = "DEFAULT" if pretrained else None
    model = model_map[model_name](weights=weights)
    model = _replace_classifier_head(model, num_classes)
    return model
