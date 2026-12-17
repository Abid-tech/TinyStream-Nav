"""Unit tests for tinystream.common.contracts. Run: pytest tests/test_contracts.py -v"""

import pytest
import torch

from tinystream.common import contracts as C


def test_sizes_are_consistent():
    assert C.IMAGE_HEIGHT == 336
    assert C.IMAGE_WIDTH == 448

    assert C.IMAGE_HEIGHT % C.PATCH_SIZE == 0
    assert C.IMAGE_WIDTH % C.PATCH_SIZE == 0

    assert C.NUM_PATCHES_HEIGHT == 24
    assert C.NUM_PATCHES_WIDTH == 32
    assert C.NUM_PATCHES == 768


def test_rectangular_rgb_tensor_specs():
    assert C.SAMPLE_SPEC["rgb"].shape == ("T", 3, 336, 448)
    assert C.STEP_INPUT_SPEC["rgb"].shape == ("B", 3, 336, 448)


def test_contract_version():
    assert C.CONTRACT_VERSION == "0.2.0"


def test_random_sample_is_valid():
    sample = C.random_sample(T=5)
    assert C.validate_sample(sample) == 5


def test_batched_sample_is_valid():
    s1, s2 = C.random_sample(T=4, seed=1), C.random_sample(T=4, seed=2)
    batch = {k: torch.stack([s1[k], s2[k]]) for k in C.SAMPLE_SPEC}
    assert C.validate_sample(batch, batched=True) == 4


def test_wrong_shape_is_rejected():
    sample = C.random_sample(T=4)
    sample["gt_rotation"] = sample["gt_rotation"][:2]       # 2 pairs instead of T-1 = 3
    with pytest.raises(C.ContractError, match="gt_rotation"):
        C.validate_sample(sample)


def test_wrong_dtype_is_rejected():
    sample = C.random_sample(T=4)
    sample["depth_mask"] = sample["depth_mask"].float()     # masks must be bool
    with pytest.raises(C.ContractError, match="depth_mask"):
        C.validate_sample(sample)


def test_missing_key_and_meta_are_rejected():
    sample = C.random_sample(T=4)
    del sample["dir_mask"]
    with pytest.raises(C.ContractError, match="dir_mask"):
        C.validate_sample(sample)
    sample = C.random_sample(T=4)
    del sample["meta"]["teacher_window"]
    with pytest.raises(C.ContractError, match="teacher_window"):
        C.validate_sample(sample)


def test_step_output_is_valid():
    out = C.random_step_output(B=3)
    C.validate_step_output(out, batch_size=3)


def test_sequence_output_is_valid():
    steps = [C.random_step_output(B=2, seed=i, first_frame=(i == 0)) for i in range(4)]
    out = {k: torch.stack([s[k] for s in steps], dim=1) for k in C.STEP_OUTPUT_SPEC if k != "memory"}
    out["memory"] = steps[-1]["memory"]
    C.validate_sequence_output(out, batch_size=2, seq_len=4)


def test_bad_values_are_rejected():
    out = C.random_step_output(B=2)
    out["translation_direction"] = out["translation_direction"] * 2      # not unit length
    with pytest.raises(C.ContractError, match="unit length"):
        C.validate_step_output(out, batch_size=2)
    out = C.random_step_output(B=2)
    out["rotation"] = out["rotation"] * 1.1                             # not orthonormal
    with pytest.raises(C.ContractError, match="orthonormal"):
        C.validate_step_output(out, batch_size=2)
    out = C.random_step_output(B=2)
    out["depth"][0, 0, 0, 0] = float("nan")
    with pytest.raises(C.ContractError, match="NaN"):
        C.validate_step_output(out, batch_size=2)
