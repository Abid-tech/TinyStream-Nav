"""Unit tests for the DINOv2 visual encoder."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tinystream.common.contracts import (
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    IMAGENET_MEAN,
    IMAGENET_STD,
    NUM_PATCHES,
)
from tinystream.models import ViTEncoder


class FakeBackbone(nn.Module):
    """Lightweight backbone mimicking the Hugging Face DINOv2 interface."""

    def __init__(self, hidden_size=384):
        super().__init__()

        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.feature_projection = nn.Linear(3, hidden_size)
        self.last_pixel_values = None

    def forward(self, pixel_values):
        self.last_pixel_values = pixel_values.detach().clone()

        batch_size = pixel_values.shape[0]

        # Generate one feature vector per image.
        pooled = pixel_values.mean(dim=(2, 3))
        patch_features = self.feature_projection(pooled)

        # Simulate 768 patch tokens.
        patch_tokens = patch_features.unsqueeze(1).expand(
            batch_size, NUM_PATCHES, -1
        )

        # Simulate a CLS token with a distinctive value.
        cls_token = torch.full(
            (batch_size, 1, self.config.hidden_size),
            999.0,
            device=pixel_values.device,
            dtype=pixel_values.dtype,
        )

        return SimpleNamespace(
            last_hidden_state=torch.cat(
                [cls_token, patch_tokens], dim=1
            )
        )


def make_encoder(freeze_backbone=True):
    backbone = FakeBackbone()

    encoder = ViTEncoder(
        backbone=backbone,
        freeze_backbone=freeze_backbone,
    )

    return encoder, backbone


def test_output_shape():
    encoder, _ = make_encoder()

    rgb = torch.rand(2, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    output = encoder(rgb)

    assert output.shape == (2, NUM_PATCHES, 256)


def test_cls_token_is_removed():
    encoder, backbone = make_encoder()

    captured = {}

    def capture_projection_input(module, inputs):
        captured["features"] = inputs[0].detach().clone()

    hook = encoder.projection.register_forward_pre_hook(
        capture_projection_input
    )

    rgb = torch.rand(1, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    encoder(rgb)

    hook.remove()

    features = captured["features"]

    assert features.shape == (1, NUM_PATCHES, 384)
    assert not torch.any(features == 999.0)


def test_imagenet_normalization_is_applied():
    encoder, backbone = make_encoder()

    rgb = torch.zeros(1, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    encoder(rgb)

    expected = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    expected = -expected / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)

    actual = backbone.last_pixel_values

    torch.testing.assert_close(
        actual[:, :, 0:1, 0:1],
        expected,
    )


def test_frozen_backbone_has_no_gradients():
    encoder, backbone = make_encoder(freeze_backbone=True)

    rgb = torch.rand(2, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    output = encoder(rgb)

    loss = output.mean()
    loss.backward()

    assert all(
        parameter.grad is None
        for parameter in backbone.parameters()
    )

    assert all(
        parameter.grad is not None
        for parameter in encoder.projection.parameters()
    )


def test_unfrozen_backbone_receives_gradients():
    encoder, backbone = make_encoder(freeze_backbone=False)

    rgb = torch.rand(2, 3, IMAGE_HEIGHT, IMAGE_WIDTH)
    output = encoder(rgb)

    output.mean().backward()

    assert any(
        parameter.grad is not None
        for parameter in backbone.parameters()
    )


def test_frozen_backbone_stays_in_eval_mode():
    encoder, backbone = make_encoder(freeze_backbone=True)

    encoder.train()

    assert encoder.training
    assert not backbone.training


def test_unfrozen_backbone_follows_training_mode():
    encoder, backbone = make_encoder(freeze_backbone=False)

    encoder.train()

    assert encoder.training
    assert backbone.training


@pytest.mark.parametrize(
    "rgb, error",
    [
        (
            torch.rand(1, 3, IMAGE_HEIGHT, IMAGE_WIDTH),
            TypeError,
        ),
        (
            torch.rand(3, IMAGE_HEIGHT, IMAGE_WIDTH),
            ValueError,
        ),
        (
            torch.rand(1, 1, IMAGE_HEIGHT, IMAGE_WIDTH),
            ValueError,
        ),
        (
            torch.rand(1, 3, IMAGE_HEIGHT - 14, IMAGE_WIDTH),
            ValueError,
        ),
    ],
)
def test_invalid_inputs_are_rejected(rgb, error):
    encoder, _ = make_encoder()

    if error is TypeError:
        rgb = rgb.to(torch.uint8)

    with pytest.raises(error):
        encoder(rgb)


def test_invalid_image_configuration_is_rejected():
    with pytest.raises(ValueError, match="divisible"):
        ViTEncoder(
            backbone=FakeBackbone(),
            image_height=330,
        )


def test_invalid_output_dimension_is_rejected():
    with pytest.raises(ValueError, match="output_dim"):
        ViTEncoder(
            backbone=FakeBackbone(),
            output_dim=0,
        )
