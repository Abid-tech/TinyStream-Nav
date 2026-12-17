import pytest
import torch

from tinystream.common.contracts import MEMORY_DIM as D
from tinystream.common.contracts import MEMORY_TOKENS as K
from tinystream.common.contracts import NUM_PATCHES as N
from tinystream.models.geometry_transformer import (
    GeometryTransformer,
    RoPE2D,
    memory_grid,
)


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    return GeometryTransformer().eval()


def test_shapes(model):
    patches, candidate = model(torch.randn(2, N, D), torch.randn(2, K, D))
    assert patches.shape == (2, N, D)
    assert candidate.shape == (2, K, D)


def test_runs_without_memory(model):
    patches, candidate = model(torch.randn(2, N, D))
    assert patches.shape == (2, N, D)
    assert candidate is None


def test_outputs_depend_on_memory_and_patches(model):
    x, memory = torch.randn(1, N, D), torch.randn(1, K, D)
    patches, candidate = model(x, memory)
    other_patches, _ = model(x, torch.randn(1, K, D))
    _, other_candidate = model(torch.randn(1, N, D), memory)
    assert not torch.allclose(patches, other_patches, atol=1e-3)
    assert not torch.allclose(candidate, other_candidate, atol=1e-3)


def test_patch_positions_matter(model):
    x = torch.randn(1, N, D)
    order = torch.randperm(N)
    a, b = model(x)[0][:, order], model(x[:, order])[0]
    assert not torch.allclose(a, b, atol=1e-3)


def test_rejects_wrong_shape(model):
    with pytest.raises(ValueError):
        model(torch.randn(1, N - 1, D))


def test_memory_layouts():
    layouts = {1: (1, 1), 16: (4, 4), 32: (4, 8), 64: (8, 8), 128: (8, 16)}
    assert {k: memory_grid(k) for k in layouts} == layouts


def test_memory_tokens_pool_their_own_region(model):
    image = torch.zeros(1, D, 24, 32)
    image[:, :, :3, :4] = 1.0  # Region of token 0 in the 8 x 8 layout.
    pooled = model._pool_regions(image.flatten(2).transpose(1, 2), 64)
    assert torch.allclose(pooled[0, 0], torch.ones(D))
    assert pooled[0, 1:].abs().max() == 0


def test_rejects_memory_that_does_not_fit(model):
    with pytest.raises(ValueError):
        model(torch.randn(1, N, D), torch.randn(1, 37, D))


@pytest.mark.parametrize(
    "shape", [(1, D), (2, K, D), (1, 0, D), (1, K, D // 2)]
)
def test_rejects_bad_memory(model, shape):
    with pytest.raises(ValueError):
        model(torch.randn(1, N, D), torch.randn(*shape))


def test_rope_axes_are_independent():
    rope, x = RoPE2D(32), torch.randn(1, 32)

    def rotate(y_pos, x_pos):
        return rope.rotate(x, *rope.tables(torch.tensor([[y_pos, x_pos]])))

    base = rotate(2.0, 3.0)
    assert torch.equal(rotate(2.0, 9.0)[:, :16], base[:, :16])
    assert torch.equal(rotate(9.0, 3.0)[:, 16:], base[:, 16:])


def test_rope_depends_only_on_relative_position():
    rope, q, k = RoPE2D(32), torch.randn(1, 32), torch.randn(1, 32)

    def score(q_pos, k_pos):
        a = rope.rotate(q, *rope.tables(torch.tensor([q_pos])))
        b = rope.rotate(k, *rope.tables(torch.tensor([k_pos])))
        return (a * b).sum()

    near, shifted = score([1.0, 2.0], [4.0, 7.0]), score([6.0, 12.0], [9.0, 17.0])
    assert torch.allclose(near, shifted, atol=1e-4)



def test_gradient_propagation(model):
    patches = torch.randn(1, N, D, requires_grad=True)
    memory = torch.randn(1, K, D, requires_grad=True)

    new_patches, candidate = model(patches, memory)

    loss = new_patches.mean() + candidate.mean()
    loss.backward()

    assert patches.grad is not None
    assert memory.grad is not None

    assert model.layers[0].qkv.weight.grad is not None


def test_outputs_are_finite(model):
    patches, candidate = model(
        torch.randn(1, N, D),
        torch.randn(1, K, D),
    )

    assert torch.isfinite(patches).all()
    assert torch.isfinite(candidate).all()



def test_rejects_integer_patch_tokens(model):
    with pytest.raises(TypeError):
        model(torch.randint(0, 255, (1, N, D)))



def test_memory_grid_rejects_zero_tokens():
    with pytest.raises(ValueError):
        memory_grid(0)

    with pytest.raises(ValueError):
        memory_grid(-1)



@pytest.mark.parametrize(
    "kwargs",
    [
        {"dim": 0},
        {"num_layers": 0},
        {"num_heads": 0},
        {"dim": 250, "num_heads": 8},
        {"dim": 256, "num_heads": 6},
        {"mlp_ratio": 0},
        {"grid_height": 0},
        {"grid_width": 0},
    ],
)
def test_rejects_invalid_configurations(kwargs):
    with pytest.raises(ValueError):
        GeometryTransformer(**kwargs)


def test_rejects_memory_batch_mismatch(model):
    patches = torch.randn(1, N, D)
    memory = torch.randn(2, K, D)

    with pytest.raises(ValueError, match="batch sizes must match"):
        model(patches, memory)


def test_accepts_valid_configuration():
    model = GeometryTransformer(dim=256, num_heads=4)
    assert model is not None


def test_rejects_empty_batch(model):
    with pytest.raises(ValueError, match="Batch size must be at least 1"):
        model(torch.randn(0, N, D))
