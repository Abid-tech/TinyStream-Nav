"""Streaming memory modules for TinyStream-Nav.

All variants share one interface, and the state is always one tensor
[B, K, D] that never grows:

    memory = module.initial(batch_size)   # episode start
    tokens = module.read(memory)          # what the transformer sees
    memory = module.update(memory, candidate, patch_tokens)  # after each frame
    memory = module.reset(memory, done)   # restart finished episodes

``candidate`` is the transformer output for the memory tokens, and
``patch_tokens`` is the encoder output for the current frame.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from tinystream.common.contracts import MEMORY_DIM, MEMORY_TOKENS, NUM_PATCHES


class StreamingMemory(nn.Module):
    """Base class. Subclasses implement update()."""

    def __init__(self, num_tokens: int, dim: int) -> None:
        super().__init__()
        if num_tokens < 1 or dim < 1:
            raise ValueError("num_tokens and dim must be positive")
        self.num_tokens = num_tokens
        self.dim = dim

    def _make_tokens(self) -> nn.Parameter:
        # Unit scale matches the layer-normalized states stored later.
        return nn.Parameter(torch.randn(1, self.num_tokens, self.dim))

    def _check_tokens(
        self,
        name: str,
        tokens: Optional[torch.Tensor],
        batch_size: Optional[int] = None,
    ) -> None:
        """Raise ValueError unless tokens is [B, K, D]."""

        if tokens is None:
            raise ValueError(f"{name} cannot be None for this memory type")

        if not isinstance(tokens, torch.Tensor):
            raise ValueError(f"{name} must be a torch.Tensor")

        if not tokens.is_floating_point():
            raise ValueError(f"{name} must be a floating-point tensor")


        batch = "B" if batch_size is None else batch_size

        if (
            tokens.ndim != 3
            or tokens.shape[0] < 1
            or tuple(tokens.shape[1:]) != (self.num_tokens, self.dim)
            or (batch_size is not None and tokens.shape[0] != batch_size)
        ):
            raise ValueError(
                f"Expected {name} [{batch}, {self.num_tokens}, {self.dim}], "
                f"got {tuple(tokens.shape)}"
            )

    @staticmethod
    def _check_batch_size(batch_size: int) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be at least 1")

    def initial(self, batch_size: int) -> torch.Tensor:
        """State at the start of an episode: [B, K, D]."""
        self._check_batch_size(batch_size)
        return self.init_tokens.expand(batch_size, -1, -1)

    def reset(self, memory: torch.Tensor, done: torch.Tensor) -> torch.Tensor:
        """Restart the rows where done [B] (bool) is True."""
        self._check_tokens("memory", memory)

        if not isinstance(done, torch.Tensor):
            raise ValueError("done must be a torch.Tensor")

        if done.dtype != torch.bool or done.shape != (memory.shape[0],):
            raise ValueError(
                f"Expected done to be bool [{memory.shape[0]}], "
                f"got {done.dtype} {tuple(done.shape)}"
            )
        fresh = self.initial(memory.shape[0]).to(
            device=memory.device, dtype=memory.dtype
        )
        # Simulators usually report done on the CPU.
        done = done.to(memory.device).view(-1, 1, 1)
        return torch.where(done, fresh, memory)

    def read(self, memory: torch.Tensor) -> Optional[torch.Tensor]:
        """Tokens given to the geometry transformer."""
        # The embedding tells memory tokens apart from patches and each other.
        self._check_tokens("memory", memory)
        return memory + self.token_embedding

    def update(
        self,
        memory: torch.Tensor,
        candidate: Optional[torch.Tensor],
        patch_tokens: torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError


class FixedTokenMemory(StreamingMemory):
    """K tokens with a learned gate: new = (1 - g) * old + g * candidate."""

    def __init__(
        self, num_tokens: int = MEMORY_TOKENS, dim: int = MEMORY_DIM
    ) -> None:
        super().__init__(num_tokens, dim)
        self.init_tokens = self._make_tokens()
        self.token_embedding = self._make_tokens()
        self.candidate_norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(2 * dim, dim)

    def update(self, memory, candidate, patch_tokens):
        self._check_tokens("memory", memory)
        self._check_tokens("candidate", candidate, memory.shape[0])
        # Normalizing the candidate keeps the state bounded on long episodes.
        candidate = self.candidate_norm(candidate)
        gate = torch.sigmoid(self.gate(torch.cat((memory, candidate), dim=-1)))
        return memory + gate * (candidate - memory)


class GRUMemory(StreamingMemory):
    """GRU ablation: the hidden state is stored as one token (K = 1)."""

    def __init__(self, num_tokens: int = 1, dim: int = MEMORY_DIM) -> None:
        if num_tokens != 1:
            raise ValueError("The contract fixes K = 1 for the GRU memory")
        super().__init__(num_tokens, dim)
        self.init_tokens = self._make_tokens()
        self.token_embedding = self._make_tokens()
        self.candidate_norm = nn.LayerNorm(dim)
        self.cell = nn.GRUCell(dim, dim)

    def update(self, memory, candidate, patch_tokens):
        self._check_tokens("memory", memory)
        self._check_tokens("candidate", candidate, memory.shape[0])
        candidate = self.candidate_norm(candidate)
        return self.cell(candidate[:, 0], memory[:, 0]).unsqueeze(1)


class NoMemory(StreamingMemory):
    """No-memory ablation: state is all zeros, never read and never changed."""

    def __init__(
        self, num_tokens: int = MEMORY_TOKENS, dim: int = MEMORY_DIM
    ) -> None:
        super().__init__(num_tokens, dim)
        self.register_buffer(
            "init_tokens", torch.zeros(1, num_tokens, dim), persistent=False
        )

    def read(self, memory):
        return None

    def update(self, memory, candidate, patch_tokens):
        self._check_tokens("memory", memory)

        if not isinstance(patch_tokens, torch.Tensor):
            raise ValueError("patch_tokens must be a torch.Tensor")

        if (
            patch_tokens.ndim != 3
            or patch_tokens.shape[0] != memory.shape[0]
            or patch_tokens.shape[2] != self.dim
            or not patch_tokens.is_floating_point()
        ):
            raise ValueError(
                "patch_tokens must be a floating-point tensor "
                f"[{memory.shape[0]}, N, {self.dim}]"
            )
        return memory


class PreviousFrameMemory(StreamingMemory):
    """Two-frame baseline: the state is the previous frame's patch tokens.

    Nothing older than one frame is kept, so K must equal the number of
    patches (768 for the contract image size).
    """

    def __init__(
        self, num_tokens: int = NUM_PATCHES, dim: int = MEMORY_DIM
    ) -> None:
        if num_tokens != NUM_PATCHES:
            raise ValueError(
                    f"PreviousFrameMemory requires num_tokens={NUM_PATCHES}, "
                    f"got {num_tokens}"
            )
        super().__init__(num_tokens, dim)
        # One learned token, repeated, stands for "no previous frame yet".
        self.init_token = nn.Parameter(torch.randn(1, 1, dim))
        # Marks tokens as previous-frame rather than current-frame.
        self.token_embedding = nn.Parameter(torch.randn(1, 1, dim))

    def initial(self, batch_size):
        self._check_batch_size(batch_size)
        return self.init_token.expand(batch_size, self.num_tokens, -1)

    def update(self, memory, candidate, patch_tokens):
        self._check_tokens("memory", memory)
        self._check_tokens("patch_tokens", patch_tokens, memory.shape[0])
        if patch_tokens.device != memory.device:
                raise ValueError("patch_tokens and memory must be on the same device")

        if patch_tokens.dtype != memory.dtype:
                raise ValueError("patch_tokens and memory must have the same dtype")

        return patch_tokens


MEMORY_TYPES = {
    "fixed_token": FixedTokenMemory,
    "gru": GRUMemory,
    "none": NoMemory,
    "previous_frame": PreviousFrameMemory,
}


def build_memory(
    memory_type: str, num_tokens: int, dim: int = MEMORY_DIM
) -> StreamingMemory:
    if memory_type not in MEMORY_TYPES:
        raise ValueError(
            f"Unknown memory type {memory_type!r}; use one of {list(MEMORY_TYPES)}"
        )
    return MEMORY_TYPES[memory_type](num_tokens=num_tokens, dim=dim)
