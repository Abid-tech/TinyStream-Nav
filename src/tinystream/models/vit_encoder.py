"""DINOv2 ViT-S/14 visual encoder for TinyStream-Nav."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from tinystream.common.contracts import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MEMORY_DIM,
    PATCH_SIZE,
)


class ViTEncoder(nn.Module):
    """Extract and project DINOv2 patch features.

    Input:
        rgb: [B, 3, H, W], float tensor with values in [0, 1].

    Output:
        patch_features: [B, N, output_dim].

    The CLS token is discarded. ImageNet normalization is performed
    internally so that training and inference use identical preprocessing.
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-small",
        pretrained: bool = True,
        freeze_backbone: bool = True,
        output_dim: int = MEMORY_DIM,
        image_height: int = IMAGE_HEIGHT,
        image_width: int = IMAGE_WIDTH,
        backbone: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()

        if output_dim <= 0:
            raise ValueError("output_dim must be positive")

        if image_height <= 0 or image_width <= 0:
            raise ValueError("Image dimensions must be positive")

        if image_height % PATCH_SIZE != 0:
            raise ValueError(
                f"image_height must be divisible by {PATCH_SIZE}"
            )

        if image_width % PATCH_SIZE != 0:
            raise ValueError(
                f"image_width must be divisible by {PATCH_SIZE}"
            )

        self.image_height = image_height
        self.image_width = image_width
        self.output_dim = output_dim
        self.freeze_backbone = freeze_backbone

        # Load DINOv2 unless a backbone was injected (e.g. in unit tests).
        if backbone is None:
            from transformers import Dinov2Config, Dinov2Model

            if pretrained:
                backbone = Dinov2Model.from_pretrained(model_name)
            else:
                config = Dinov2Config.from_pretrained(model_name)
                backbone = Dinov2Model(config)

        self.backbone = backbone

        if not hasattr(self.backbone, "config"):
            raise ValueError("The backbone must expose a config attribute")

        if not hasattr(self.backbone.config, "hidden_size"):
            raise ValueError(
                "The backbone config must expose hidden_size"
            )

        backbone_dim = self.backbone.config.hidden_size

        # Project DINOv2 features: 384 -> 256 by default.
        self.projection = nn.Linear(backbone_dim, output_dim)

        # ImageNet normalization statistics.
        self.register_buffer(
            "image_mean",
            torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "image_std",
            torch.tensor(IMAGENET_STD).view(1, 3, 1, 1),
            persistent=False,
        )

        if self.freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

            self.backbone.eval()

    def train(self, mode: bool = True) -> "ViTEncoder":
        """Keep a frozen backbone in evaluation mode during training."""
        super().train(mode)

        if self.freeze_backbone:
            self.backbone.eval()

        return self

    def forward(self, rgb: torch.Tensor) -> torch.Tensor:
        """Convert an RGB batch into projected patch features."""

        if not isinstance(rgb, torch.Tensor):
            raise TypeError("rgb must be a torch.Tensor")

        if rgb.ndim != 4:
            raise ValueError(
                f"Expected RGB shape [B, 3, H, W], got {tuple(rgb.shape)}"
            )

        if rgb.shape[1] != 3:
            raise ValueError(
                f"Expected 3 RGB channels, got {rgb.shape[1]}"
            )

        if rgb.shape[2] != self.image_height or rgb.shape[3] != self.image_width:
            raise ValueError(
                f"Expected image size {self.image_height}x{self.image_width}, "
                f"got {rgb.shape[2]}x{rgb.shape[3]}"
            )

        if not torch.is_floating_point(rgb):
            raise TypeError("rgb must have a floating-point dtype")

        # Normalize RGB internally using ImageNet statistics.
        mean = self.image_mean.to(dtype=rgb.dtype)
        std = self.image_std.to(dtype=rgb.dtype)
        normalized_rgb = (rgb - mean) / std

        # Extract DINOv2 features.
        if self.freeze_backbone:
            with torch.no_grad():
                outputs = self.backbone(pixel_values=normalized_rgb)
        else:
            outputs = self.backbone(pixel_values=normalized_rgb)

        # DINOv2 output: [B, 1 + N, backbone_dim].
        # Remove the CLS token and retain only spatial patch tokens.
        patch_features = outputs.last_hidden_state[:, 1:, :]

        expected_patches = (
            (self.image_height // PATCH_SIZE)
            * (self.image_width // PATCH_SIZE)
        )

        if patch_features.shape[1] != expected_patches:
            raise RuntimeError(
                f"Expected {expected_patches} patch tokens, "
                f"got {patch_features.shape[1]}"
            )

        # Project features to the shared model dimension.
        return self.projection(patch_features)
