"""Model core: encoder + geometry transformer + streaming memory."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Tuple

import torch
import torch.nn as nn

from tinystream.models.geometry_transformer import GeometryTransformer
from tinystream.models.memory import (
    PreviousFrameMemory,
    StreamingMemory,
    build_memory,
)
from tinystream.models.vit_encoder import ViTEncoder


class ModelCore(nn.Module):
    """One streaming step: (rgb, memory) -> (patch_tokens, new memory)."""

    def __init__(
        self,
        encoder: nn.Module,
        transformer: GeometryTransformer,
        memory: StreamingMemory,
    ) -> None:
        super().__init__()
        if transformer.dim != memory.dim:
            raise ValueError("Transformer and memory dimensions must match")
        if (
            isinstance(memory, PreviousFrameMemory)
            and memory.num_tokens != transformer.num_patches
        ):
            raise ValueError(
                f"previous_frame memory needs num_tokens = "
                f"{transformer.num_patches} (one per patch), "
                f"got {memory.num_tokens}"
            )
        self.encoder = encoder
        self.transformer = transformer
        self.memory = memory

    @classmethod
    def from_config(
        cls, model_cfg: Mapping[str, Any], backbone: Optional[nn.Module] = None
    ) -> "ModelCore":
        """Build from the ``model`` section of a YAML config."""
        enc = model_cfg["encoder"]
        geo = model_cfg["geometry_transformer"]
        mem = model_cfg["memory"]
        dim = geo["hidden_dim"]
        if enc["feature_dim"] != dim or mem["feature_dim"] != dim:
            raise ValueError("All feature dimensions must equal hidden_dim")
        return cls(
            ViTEncoder(
                model_name=enc["backbone"],
                pretrained=enc["pretrained"],
                freeze_backbone=enc["freeze_backbone"],
                output_dim=dim,
                backbone=backbone,
            ),
            GeometryTransformer(
                dim=dim,
                num_layers=geo["num_layers"],
                num_heads=geo["num_heads"],
                mlp_ratio=geo["mlp_ratio"],
            ),
            build_memory(mem["type"], mem["num_tokens"], dim),
        )

    def initial_memory(self, batch_size: int) -> torch.Tensor:
        return self.memory.initial(batch_size)

    def reset_memory(
        self, memory: torch.Tensor, done: torch.Tensor
    ) -> torch.Tensor:
        """Restart memory for the batch rows where done [B] is True."""
        return self.memory.reset(memory, done)

    def forward(
        self, rgb: torch.Tensor, memory: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run one frame.

        Args:
            rgb: [B, 3, H, W] in [0, 1].
            memory: [B, K, D], or None at episode start.

        Returns:
            patch_tokens [B, N, D] and updated memory [B, K, D], both float32
            even under mixed precision, as the contract requires.
        """
        batch = rgb.shape[0]
        if memory is None:
            memory = self.memory.initial(batch)
        expected = (batch, self.memory.num_tokens, self.memory.dim)
        if tuple(memory.shape) != expected:
            raise ValueError(
                f"Expected memory {expected}, got {tuple(memory.shape)}"
            )
        encoded = self.encoder(rgb)
        patches, candidate = self.transformer(
            encoded, self.memory.read(memory)
        )
        new_memory = self.memory.update(memory, candidate, encoded)
        return patches.float(), new_memory.float()