from pathlib import Path

import pytest
import torch
import torch.nn as nn
import yaml

from tinystream.common.contracts import (
    NUM_PATCHES,
    STEP_OUTPUT_SPEC,
    check_tensor,
)
from tinystream.common.contracts import MEMORY_DIM as D
from tinystream.models.core import ModelCore
from tinystream.models.geometry_transformer import GeometryTransformer
from tinystream.models.memory import build_memory

VARIANTS = [
    ("fixed_token", 64),
    ("gru", 1),
    ("none", 64),
    ("previous_frame", NUM_PATCHES),
]

STATEFUL = VARIANTS[:2]
GRID = (8, 8)
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "ablations"


def grid_for(kind):
    return (24, 32) if kind == "previous_frame" else GRID


def make_core(kind, tokens):
    """Core with an identity encoder: input is already patch tokens."""
    torch.manual_seed(0)
    grid = grid_for(kind)

    transformer = GeometryTransformer(
        grid_height=grid[0],
        grid_width=grid[1],
        num_layers=1,
        num_heads=4,
    )

    return ModelCore(
        nn.Identity(),
        transformer,
        build_memory(kind, tokens),
    )


def frame(batch=2, kind=None):
    grid = grid_for(kind) if kind else GRID
    return torch.randn(batch, grid[0] * grid[1], D)


@pytest.mark.parametrize("kind,tokens", VARIANTS)
def test_100_steps_keep_shape_and_stay_bounded(kind, tokens):
    core, memory = make_core(kind, tokens), None
    steps = 5 if kind == "previous_frame" else 100

    with torch.no_grad():
        for _ in range(steps):
            patches, memory = core(frame(kind=kind), memory)
            check_tensor(
                "memory",
                memory,
                STEP_OUTPUT_SPEC["memory"],
                {"B": 2, "K": tokens, "D": D},
            )

    assert torch.isfinite(patches).all()
    assert memory.abs().max() < 20


@pytest.mark.parametrize("kind,tokens", VARIANTS)
def test_none_means_episode_start(kind, tokens):
    core, x = make_core(kind, tokens), frame(kind=kind)
    a, b = core(x, None), core(x, core.initial_memory(2))
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


@pytest.mark.parametrize("kind,tokens", STATEFUL)
def test_reset_only_restarts_finished_rows(kind, tokens):
    core = make_core(kind, tokens)
    _, memory = core(frame())
    reset = core.reset_memory(memory, torch.tensor([True, False]))
    assert torch.equal(reset[0], core.initial_memory(1)[0])
    assert torch.equal(reset[1], memory[1])


@pytest.mark.parametrize("kind,tokens", STATEFUL)
def test_memory_carries_the_past(kind, tokens):
    core, x = make_core(kind, tokens), frame()
    a = core(x, core(frame())[1])[0]
    b = core(x, core(frame())[1])[0]
    assert not torch.allclose(a, b, atol=1e-4)


def test_no_memory_ignores_the_past():
    core, x = make_core("none", 64), frame()
    memory = torch.randn(2, 64, D)
    patches, returned = core(x, memory)
    assert torch.equal(returned, memory)
    assert torch.equal(patches, core(x)[0])


@pytest.mark.parametrize("kind,tokens", STATEFUL)
def test_gradients_flow_back_through_time(kind, tokens):
    core, first = make_core(kind, tokens), frame().requires_grad_()
    memory = core(first)[1]
    for _ in range(3):
        patches, memory = core(frame(kind=kind), memory)
    patches.square().sum().backward()
    assert first.grad.abs().sum() > 0
    assert all(p.grad is not None for p in core.memory.parameters())


@pytest.mark.parametrize("kind,tokens", VARIANTS)
def test_float32_under_mixed_precision(kind, tokens):
    core = make_core(kind, tokens)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, memory = core(frame(kind=kind))
        patches, memory = core(frame(kind=kind), memory)
    assert patches.dtype == memory.dtype == torch.float32


@pytest.mark.parametrize("kind,tokens", VARIANTS)
def test_configs_build(kind, tokens):
    cfg = yaml.safe_load((CONFIG_DIR / f"memory_{kind}.yaml").read_text())["model"]

    class Backbone(nn.Module):
        config = type("Config", (), {"hidden_size": 384})()

    core = ModelCore.from_config(cfg, backbone=Backbone())
    expected = NUM_PATCHES if kind == "previous_frame" else tokens
    assert core.initial_memory(2).shape == (2, expected, D)


def test_previous_frame_sees_exactly_two_frames():
    core = make_core("previous_frame", NUM_PATCHES)
    x = frame(kind="previous_frame")

    def run(first, second):
        memory = core(second, core(first)[1])[1]
        return core(x, memory)[0]

    older = frame(kind="previous_frame")
    previous = frame(kind="previous_frame")

    same = run(older, previous)

    assert torch.equal(same, run(frame(kind="previous_frame"), previous))
    assert not torch.allclose(
        same,
        run(frame(kind="previous_frame"), frame(kind="previous_frame")),
        atol=1e-4,
    )


def test_previous_frame_needs_one_token_per_patch():
    with pytest.raises(ValueError):
        make_core("previous_frame", 16)  # Fails when built, not mid-training.


def test_previous_frame_reset():
    core = make_core("previous_frame", NUM_PATCHES)
    _, memory = core(frame(kind="previous_frame"))

    reset = core.reset_memory(memory, torch.tensor([True, False]))

    assert torch.equal(reset[0], core.initial_memory(1)[0])
    assert torch.equal(reset[1], memory[1])


def test_wrong_memory_shape_is_rejected():
    with pytest.raises(ValueError):
        make_core("fixed_token", 64)(frame(), torch.randn(2, 8, D))


@pytest.mark.parametrize("kind,tokens", VARIANTS)
def test_initial_rejects_empty_batch(kind, tokens):
    with pytest.raises(ValueError):
        build_memory(kind, tokens).initial(0)


@pytest.mark.parametrize("kind,tokens", STATEFUL)
@pytest.mark.parametrize("shape", [None, (1, 1, D), (2, 3, D), (2, D)])
def test_update_rejects_bad_candidate(kind, tokens, shape):
    memory = build_memory(kind, tokens)
    candidate = None if shape is None else torch.randn(*shape)
    with pytest.raises(ValueError):
        memory.update(memory.initial(2), candidate, frame())


@pytest.mark.parametrize(
    "done",
    [torch.tensor([True]), torch.tensor([True] * 3), torch.tensor([1.0, 0.0])],
)
def test_reset_rejects_bad_done(done):
    memory = build_memory("fixed_token", 64)
    with pytest.raises(ValueError):
        memory.reset(memory.initial(2), done)


def test_reset_rejects_wrong_memory_shape():
    with pytest.raises(ValueError):
        build_memory("fixed_token", 64).reset(
            torch.randn(2, 8, D), torch.tensor([True, False])
        )