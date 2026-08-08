"""Attention extraction for Vision Transformer explanation."""

import torch
import numpy as np


class AttentionExtractor:
    """
    Extracts and aggregates attention maps from a Vision Transformer.

    This reveals which image patches the model focused on when
    making a classification decision.
    """

    def __init__(self, model: torch.nn.Module):
        """
        Args:
            model: A Vision Transformer model (MiniViT or torchvision ViT).
        """
        self.model = model

    def extract_attention_maps(self, x: torch.Tensor) -> list:
        """
        Extract attention weights from all transformer layers.

        Args:
            x: Input tensor (1, C, H, W).

        Returns:
            List of attention tensors per layer, each of shape
            (num_heads, n_patches+1, n_patches+1).
        """
        self.model.eval()
        with torch.no_grad():
            if hasattr(self.model, "blocks"):
                # MiniViT returns (logits, [per-layer attention (B, H, N, N)])
                _, all_attentions = self.model(x, return_attention=True)
            else:
                # Torchvision ViT — capture MHA weights via hooks
                all_attentions = self._extract_torchvision_attention(x)

        # Remove batch dimension
        return [attn.squeeze(0) for attn in all_attentions]

    @staticmethod
    def _force_attention_weights(module, args, kwargs):
        """
        Forward pre-hook for nn.MultiheadAttention (registered with
        ``with_kwargs=True``).

        torchvision's ViT encoder blocks call the attention module with
        ``need_weights=False`` (discarding the weights).  This hook forces
        ``need_weights=True`` (and keeps per-head weights) so a regular
        forward hook can capture them.
        """
        kwargs = dict(kwargs)
        kwargs["need_weights"] = True
        kwargs["average_attn_weights"] = False  # keep per-head (B, H, N, N)
        return args, kwargs

    def _extract_torchvision_attention(self, x: torch.Tensor) -> list:
        """
        Capture per-layer attention weights from a torchvision ViT.

        Returns:
            List of attention tensors per layer, each (B, H, N, N).
        """
        captured = []
        pre_handles = []
        post_handles = []

        for block in self.model.encoder.layers:
            mha = block.self_attention
            pre_handles.append(
                mha.register_forward_pre_hook(
                    self._force_attention_weights, with_kwargs=True
                )
            )
            post_handles.append(
                mha.register_forward_hook(
                    lambda mod, inp, out: captured.append(out[1].detach())
                )
            )

        try:
            with torch.no_grad():
                self.model(x)
        finally:
            for handle in pre_handles + post_handles:
                handle.remove()

        return captured

    def get_cls_attention(self, x: torch.Tensor, layer_idx: int = -1,
                          head_idx: int = None) -> np.ndarray:
        """
        Get attention from the CLS token to all patches in a specific layer.

        Args:
            x: Input tensor (1, C, H, W).
            layer_idx: Which layer to extract from (-1 = last layer).
            head_idx: Which head to use. If None, averages all heads.

        Returns:
            Attention map (n_patches,) — how much each patch matters to the CLS token.
        """
        attention_maps = self.extract_attention_maps(x)
        attn = attention_maps[layer_idx]  # (num_heads, N, N)

        if head_idx is not None:
            attn = attn[head_idx]         # (N, N)
        else:
            attn = attn.mean(dim=0)       # average over heads → (N, N)

        # CLS token is at index 0
        cls_attn = attn[0, 1:]            # exclude CLS→CLS self-attention
        return cls_attn.cpu().numpy()

    def aggregate_attention(self, x: torch.Tensor) -> np.ndarray:
        """
        Aggregate attention across all layers using rollout (attention flow).

        This gives a single map showing how information flows from each
        patch to the CLS token through the entire network.

        Returns:
            Aggregated attention map (n_patches,).
        """
        attention_maps = self.extract_attention_maps(x)
        num_layers = len(attention_maps)

        # Start with identity + attention of the first layer
        n = attention_maps[0].shape[-1]
        attn_rollout = torch.eye(n).unsqueeze(0).to(attention_maps[0].device)

        for attn in attention_maps:
            # Add residual connection (identity)
            attn = attn + torch.eye(n).unsqueeze(0).to(attn.device)
            # Normalize
            attn = attn / attn.sum(dim=-1, keepdim=True)
            # Multiply (rollout)
            attn_rollout = attn_rollout @ attn

        # Average over heads
        attn_rollout = attn_rollout.mean(dim=0)  # (N, N)
        cls_attn = attn_rollout[0, 1:]            # exclude CLS→CLS
        return cls_attn.cpu().numpy()

    def get_raw_scores(self, x: torch.Tensor) -> np.ndarray:
        """
        Get raw attention scores (unnormalized) — useful for fuzzy logic.

        Returns:
            Raw attention scores (n_patches,) from the last layer, averaged over heads.
        """
        attn_maps = self.extract_attention_maps(x)
        last_attn = attn_maps[-1]  # (num_heads, N, N)
        avg_attn = last_attn.mean(dim=0)  # (N, N)
        return avg_attn[0, 1:].cpu().numpy()  # CLS→patches
