"""Reduced geometry transformer for TinyStream-Nav.

Processes ONE frame. Every layer is self-attention over
[memory tokens + patch tokens], so patches read the past from memory and
memory tokens gather what is worth keeping from the current frame.

Each memory token is tied to one region of the image: it carries that
region's position, and its candidate content starts from that region's pooled
patch features. Without this, memory has to discover how to copy a frame
before any motion can be learned, and training can stall at chance level.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from tinystream.common.contracts import (
    MEMORY_DIM,
    NUM_PATCHES_HEIGHT,
    NUM_PATCHES_WIDTH,
)


def memory_grid(num_tokens: int) -> Tuple[int, int]:
    """Most square (rows, columns) layout: 16 -> 4x4, 32 -> 4x8, 64 -> 8x8."""
    if num_tokens < 1:
        raise ValueError("num_tokens must be at least 1")

    rows = int(num_tokens**0.5)
    while num_tokens % rows:
        rows -= 1
    return rows, num_tokens // rows


class RoPE2D(nn.Module):
    """Axial 2D rotary position embedding.

    The first half of each head is rotated by y, the second half by x.
    """

    def __init__(self, head_dim: int, base: float = 100.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError("head_dim must be divisible by 4 for 2D RoPE")
        quarter = head_dim // 4
        self.register_buffer(
            "inv_freq",
            base ** (-torch.arange(quarter).float() / quarter),
            persistent=False,
        )

    def tables(
        self, pos: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return cos_y, sin_y, cos_x, sin_x, each [tokens, head_dim / 4]."""
        y_angles = pos[:, 0:1] * self.inv_freq
        x_angles = pos[:, 1:2] * self.inv_freq
        return y_angles.cos(), y_angles.sin(), x_angles.cos(), x_angles.sin()

    @staticmethod
    def _rotate_axis(
        x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        cos, sin = cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, a * sin + b * cos), dim=-1)

    @staticmethod
    def rotate(
        x: torch.Tensor,
        cos_y: torch.Tensor,
        sin_y: torch.Tensor,
        cos_x: torch.Tensor,
        sin_x: torch.Tensor,
    ) -> torch.Tensor:
        """Rotate the y and x feature groups independently."""
        y_features, x_features = x.chunk(2, dim=-1)
        return torch.cat(
            (
                RoPE2D._rotate_axis(y_features, cos_y, sin_y),
                RoPE2D._rotate_axis(x_features, cos_x, sin_x),
            ),
            dim=-1,
        )


class TransformerLayer(nn.Module):
    """Pre-norm self-attention (with QK normalization) and MLP."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        hidden = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.q_norm = nn.LayerNorm(dim // num_heads)
        self.k_norm = nn.LayerNorm(dim // num_heads)
        self.out = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        cos_y: torch.Tensor,
        sin_y: torch.Tensor,
        cos_x: torch.Tensor,
        sin_x: torch.Tensor,
    ) -> torch.Tensor:
        q, k, v = (
            part.unflatten(-1, (self.num_heads, -1)).transpose(1, 2)
            for part in self.qkv(self.norm1(x)).chunk(3, dim=-1)
        )
        q = RoPE2D.rotate(
            self.q_norm(q), cos_y, sin_y, cos_x, sin_x
        ).to(v.dtype)
        k = RoPE2D.rotate(
            self.k_norm(k), cos_y, sin_y, cos_x, sin_x
        ).to(v.dtype)
        y = F.scaled_dot_product_attention(q, k, v)
        x = x + self.out(y.transpose(1, 2).flatten(2))
        return x + self.mlp(self.norm2(x))


class GeometryTransformer(nn.Module):
    """Joint self-attention over memory and patch tokens of one frame.

    Input:
        patch_tokens: [B, N, D] from ViTEncoder.
        memory: [B, K, D], or None to run without memory.

    Output:
        patch_tokens: [B, N, D].
        memory_candidate: [B, K, D], or None if no memory was given. The
            memory module decides how much of it to store.
    """

    def __init__(
        self,
        dim: int = MEMORY_DIM,
        num_layers: int = 4,
        num_heads: int = 8,
        mlp_ratio: float = 4.0,
        grid_height: int = NUM_PATCHES_HEIGHT,
        grid_width: int = NUM_PATCHES_WIDTH,
    ) -> None:
        super().__init__()
        if dim <= 0:
            raise ValueError("dim must be positive")

        if num_layers < 1:
            raise ValueError("num_layers must be at least 1")

        if num_heads < 1:
            raise ValueError("num_heads must be at least 1")

        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")

        if (dim // num_heads) % 4 != 0:
            raise ValueError(
                "Attention head dimension must be divisible by 4 for 2D RoPE"
            )

        if mlp_ratio <= 0 or int(dim * mlp_ratio) < 1:
            raise ValueError("mlp_ratio must produce a positive MLP dimension")

        if grid_height < 1 or grid_width < 1:
            raise ValueError("Grid dimensions must be positive")

        self.dim = dim
        self.grid = (grid_height, grid_width)
        self.num_patches = grid_height * grid_width
        self.layers = nn.ModuleList(
            TransformerLayer(dim, num_heads, mlp_ratio)
            for _ in range(num_layers)
        )
        self.patch_norm = nn.LayerNorm(dim)
        self.rope = RoPE2D(dim // num_heads)

        ys, xs = torch.meshgrid(
            torch.arange(grid_height), torch.arange(grid_width), indexing="ij"
        )
        self.register_buffer(
            "patch_positions",
            torch.stack((ys, xs), dim=-1).flatten(0, 1).float(),
            persistent=False,
        )

    def _memory_positions(self, num_tokens: int) -> torch.Tensor:
        """Centre of each memory token's region, in patch coordinates."""
        rows, cols = memory_grid(num_tokens)
        height, width = self.grid
        if rows > height or cols > width:
            raise ValueError(
                f"{num_tokens} memory tokens need a {rows}x{cols} layout, "
                f"which does not fit the {height}x{width} patch grid"
            )
        device = self.patch_positions.device
        ys = (torch.arange(rows, device=device) + 0.5) * height / rows - 0.5
        xs = (torch.arange(cols, device=device) + 0.5) * width / cols - 0.5
        ys, xs = torch.meshgrid(ys, xs, indexing="ij")
        return torch.stack((ys, xs), dim=-1).flatten(0, 1)

    def _pool_regions(
        self, patch_tokens: torch.Tensor, num_tokens: int
    ) -> torch.Tensor:
        """Average the patches of each memory region: [B, N, D] -> [B, K, D]."""
        image = patch_tokens.transpose(1, 2).unflatten(2, self.grid)
        pooled = F.adaptive_avg_pool2d(image, memory_grid(num_tokens))
        return pooled.flatten(2).transpose(1, 2)

    def forward(
        self, patch_tokens: torch.Tensor, memory: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        expected = (self.num_patches, self.dim)
        if patch_tokens.ndim != 3 or tuple(patch_tokens.shape[1:]) != expected:
            raise ValueError(
                f"Expected patch tokens [B, {expected[0]}, {expected[1]}], "
                f"got {tuple(patch_tokens.shape)}"
            )
        if not torch.is_floating_point(patch_tokens):
            raise TypeError("patch_tokens must have a floating-point dtype")
        if patch_tokens.shape[0] < 1:
            raise ValueError("Batch size must be at least 1")

        if memory is None:
            x, positions, num_memory = patch_tokens, self.patch_positions, 0
        else:
            if memory.ndim != 3:
                raise ValueError(
                    f"Expected memory [B, K, D], got {tuple(memory.shape)}"
                )
            if memory.shape[0] != patch_tokens.shape[0]:
                raise ValueError("Memory and patch batch sizes must match")
            if memory.shape[1] < 1:
                raise ValueError("Memory must contain at least one token")
            if memory.shape[2] != self.dim:
                raise ValueError(
                    f"Expected memory dimension {self.dim}, "
                    f"got {memory.shape[2]}"
                )
            if memory.device != patch_tokens.device:
                raise ValueError(
                    "Memory and patch tokens must be on the same device"
                )
            num_memory = memory.shape[1]
            x = torch.cat((memory.to(patch_tokens.dtype), patch_tokens), dim=1)
            positions = torch.cat(
                (self._memory_positions(num_memory), self.patch_positions)
            )

        cos_y, sin_y, cos_x, sin_x = self.rope.tables(positions)
        for layer in self.layers:
            x = layer(x, cos_y, sin_y, cos_x, sin_x)

        new_patches = self.patch_norm(x[:, num_memory:])
        if memory is None:
            return new_patches, None
        pooled = self._pool_regions(patch_tokens, num_memory)
        return new_patches, x[:, :num_memory] + pooled
