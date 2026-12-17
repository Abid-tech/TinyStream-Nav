"""Shared interface contract for TinyStream-Nav.

Owner: Member A. Every other module builds against this file.
Change it only through a pull request approved by all three members, and
bump CONTRACT_VERSION when you do.

What this file fixes:
    1. Sizes (image, depth, memory).
    2. Conventions (camera axes, pose direction, units, depth type).
    3. The dataset sample format (what Phase 1 produces).
    4. The model input/output format (what Phase 2 produces, Phase 3 consumes).
    5. Validators that every module calls in its tests.

Shape symbols used in the specs below:
    T   = number of frames in one training sequence
    T-1 = number of consecutive frame pairs in that sequence
    B   = batch size
    K   = number of memory tokens
    D   = memory / token feature dimension
A DataLoader adds a leading batch dim, so a sample spec [T, 3, H, W]
becomes [B, T, 3, H, W] after batching (see validate_sample(batched=True)).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple, Union

import torch

CONTRACT_VERSION = "0.3.0"

# ---------------------------------------------------------------------------
# 1. Sizes
# ---------------------------------------------------------------------------

# Student RGB input: 448x336, preserving the dataset's 4:3 aspect ratio.
# DINOv2 ViT-S/14 produces a 32x24 patch grid (768 visual tokens).
PATCH_SIZE = 14
IMAGE_HEIGHT = 336
IMAGE_WIDTH = 448
NUM_PATCHES_HEIGHT = IMAGE_HEIGHT // PATCH_SIZE
NUM_PATCHES_WIDTH = IMAGE_WIDTH // PATCH_SIZE
NUM_PATCHES = NUM_PATCHES_HEIGHT * NUM_PATCHES_WIDTH

DEPTH_SIZE = 64          # depth maps (GT, teacher, prediction) are 64 x 64
MEMORY_TOKENS = 64       # K, initial value, tune after profiling
MEMORY_DIM = 256         # D, initial value, tune after profiling

# Below this translation (meters) a step counts as rotation-only and its
# translation direction is undefined. Habitat's default forward step is 0.25 m.
MIN_TRANSLATION_M = 0.01

assert IMAGE_HEIGHT % PATCH_SIZE == 0, "IMAGE_HEIGHT must be divisible by PATCH_SIZE"
assert IMAGE_WIDTH % PATCH_SIZE == 0, "IMAGE_WIDTH must be divisible by PATCH_SIZE"

# ImageNet statistics. Datasets store RGB in [0, 1]; the encoder applies this
# normalization internally, so training and inference can never disagree.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------------------
# 2. Conventions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Conventions:
    """Every label, teacher output, model output and localization module uses these."""

    # Camera frame: OpenCV. x = right, y = down, z = forward (optical axis).
    # VGGT already uses this; Habitat (OpenGL: x right, y up, z backward) is
    # converted by geometry.habitat_camera_pose_to_c2w().
    camera_axes: str = "opencv_x_right_y_down_z_forward"

    # Absolute poses are camera-to-world 4x4 matrices T_wc:
    #   p_world = R_wc @ p_cam + t_wc ; t_wc is the camera centre in world.
    pose_type: str = "camera_to_world"

    # World frame: Habitat world (y up, metres). Only used for absolute poses;
    # all supervision is relative, so the world frame never reaches the model.
    world_frame: str = "habitat_world_y_up"

    # Relative pose for pair (t-1, t):
    #   T_rel = inv(T_w_{t-1}) @ T_w_t
    # = pose of camera t expressed in camera t-1's frame = the camera's motion
    # from t-1 to t. Moving straight forward 0.25 m gives t_rel = [0, 0, 0.25].
    relative_pose: str = "prev_to_curr_in_prev_frame"

    translation_units: str = "meters"
    rotation_format: str = "matrix_3x3"          # model predicts 6D, outputs matrix

    # Depth = z-depth (distance along the optical axis), not ray length.
    depth_type: str = "z_depth"
    depth_units: str = "meters"                  # Habitat GT and model prediction
    teacher_depth_units: str = "vggt_native_scale"  # aligned per image in the loss
    depth_invalid_value: float = 0.0             # invalid pixels are 0 AND masked

    # Camera vs robot: the camera is rigidly mounted on the agent with no
    # pitch/roll offset (Habitat default), so camera yaw == robot yaw and the
    # camera sits sensor_height metres above the agent base.
    camera_robot_relation: str = "rigid_same_yaw_height_offset"

    # RGB stored as float32 in [0, 1], channels first; normalization is done
    # inside the encoder.
    rgb_format: str = "float32_0_1_CHW"


CONVENTIONS = Conventions()


# ---------------------------------------------------------------------------
# 3. Tensor specs
# ---------------------------------------------------------------------------

Dim = Union[int, str]


@dataclass(frozen=True)
class TensorSpec:
    shape: Tuple[Dim, ...]
    dtype: torch.dtype
    description: str


# One training sample = one sequence of T consecutive frames from ONE episode.
# Pose arrays are indexed by pair: index i describes frames (i, i+1).
SAMPLE_SPEC: Dict[str, TensorSpec] = {
    "rgb": TensorSpec(("T", 3, IMAGE_HEIGHT, IMAGE_WIDTH), torch.float32,
                      "RGB in [0, 1]"),
    "depth_metric": TensorSpec(("T", 1, DEPTH_SIZE, DEPTH_SIZE), torch.float32,
                               "Habitat z-depth in metres, 0 where invalid"),
    "depth_mask": TensorSpec(("T", 1, DEPTH_SIZE, DEPTH_SIZE), torch.bool,
                             "True where depth_metric is valid"),
    "teacher_depth": TensorSpec(("T", 1, DEPTH_SIZE, DEPTH_SIZE), torch.float32,
                                "VGGT depth in its native scale, 0 where invalid"),
    "teacher_depth_mask": TensorSpec(("T", 1, DEPTH_SIZE, DEPTH_SIZE), torch.bool,
                                     "True where teacher_depth is valid"),
    "teacher_depth_conf": TensorSpec(("T", 1, DEPTH_SIZE, DEPTH_SIZE), torch.float32,
                                     "VGGT depth confidence (1 if unavailable)"),
    "teacher_rotation": TensorSpec(("T-1", 3, 3), torch.float32,
                                   "VGGT relative rotation, pair (t-1, t)"),
    "teacher_translation_dir": TensorSpec(("T-1", 3), torch.float32,
                                          "VGGT unit translation direction"),
    "gt_rotation": TensorSpec(("T-1", 3, 3), torch.float32,
                              "Habitat relative rotation"),
    "gt_translation_dir": TensorSpec(("T-1", 3), torch.float32,
                                     "Habitat unit translation direction (0 if rotation-only)"),
    "gt_translation_mag": TensorSpec(("T-1", 1), torch.float32,
                                     "Habitat translation magnitude in metres"),
    "pose_mask": TensorSpec(("T-1",), torch.bool,
                            "True if the pair has a valid relative pose"),
    "dir_mask": TensorSpec(("T-1",), torch.bool,
                           "True if magnitude >= MIN_TRANSLATION_M (direction defined)"),
    "camera_intrinsics": TensorSpec(("T", 3, 3), torch.float32,
                                    "K for the IMAGE_WIDTH x IMAGE_HEIGHT RGB image (rescale for depth)"),
    "frame_indices": TensorSpec(("T",), torch.int64,
                                "Frame index inside the episode"),
    "pair_indices": TensorSpec(("T-1", 2), torch.int64,
                               "Episode frame indices (t-1, t) of each pair"),
}

# Non-tensor fields every sample carries under sample["meta"].
SAMPLE_META_KEYS = (
    "episode_id",            # str
    "scene_id",              # str
    "split",                 # "train" | "val" | "test"
    "contract_version",      # CONTRACT_VERSION at generation time
    "teacher_checkpoint",    # e.g. "facebook/VGGT-1B"
    "teacher_window",        # int, past-only window length W
    "original_resolution",   # (H, W) rendered by Habitat
    "processed_resolution",  # (IMAGE_HEIGHT, IMAGE_WIDTH)
)

# Model: one streaming step.
STEP_INPUT_SPEC: Dict[str, TensorSpec] = {
    "rgb": TensorSpec(("B", 3, IMAGE_HEIGHT, IMAGE_WIDTH), torch.float32, "current frame"),
    "memory": TensorSpec(("B", "K", "D"), torch.float32,
                         "previous memory; pass None at episode start"),
}

STEP_OUTPUT_SPEC: Dict[str, TensorSpec] = {
    "depth": TensorSpec(("B", 1, DEPTH_SIZE, DEPTH_SIZE), torch.float32, "metric depth, > 0"),
    "rotation": TensorSpec(("B", 3, 3), torch.float32, "relative rotation prev->curr"),
    "translation_direction": TensorSpec(("B", 3), torch.float32, "unit vector"),
    "translation_magnitude": TensorSpec(("B", 1), torch.float32, "metres, >= 0"),
    "pose_valid": TensorSpec(("B",), torch.bool, "False on the first frame of an episode"),
    "memory": TensorSpec(("B", "K", "D"), torch.float32, "updated memory, same shape"),
}

# forward_sequence returns the same keys with a time dim after B:
#   depth [B, T, 1, 64, 64], rotation [B, T, 3, 3], ..., memory = FINAL memory [B, K, D].
# Pose output at time t is the motion (t-1 -> t), so it lines up with label t-1:
#   outputs["rotation"][:, 1:]  <->  sample["gt_rotation"]
# outputs[...][:, 0] is the first frame and has pose_valid == False when the
# sequence starts at the beginning of an episode.

# Memory: always one tensor [B, K, D]. The GRU ablation uses K = 1 (hidden
# state as one token). The no-memory ablation returns its input memory unchanged.
# The runtime treats memory as opaque: store it, pass it back, reset with None.


# ---------------------------------------------------------------------------
# 4. Validators
# ---------------------------------------------------------------------------

class ContractError(ValueError):
    """Raised when a tensor dict does not match the contract."""


def _resolve(dim: Dim, sizes: Mapping[str, int]) -> int:
    if isinstance(dim, int):
        return dim
    if dim == "T-1":
        return sizes["T"] - 1
    return sizes[dim]


def check_tensor(name: str, x, spec: TensorSpec, sizes: Mapping[str, int],
                 leading: Tuple[int, ...] = ()) -> None:
    """Check one tensor's type, dtype and shape against its spec."""
    if not isinstance(x, torch.Tensor):
        raise ContractError(f"{name}: expected torch.Tensor, got {type(x).__name__}")
    if x.dtype != spec.dtype:
        raise ContractError(f"{name}: dtype {x.dtype}, expected {spec.dtype}")
    expected = tuple(leading) + tuple(_resolve(d, sizes) for d in spec.shape)
    if tuple(x.shape) != expected:
        raise ContractError(f"{name}: shape {tuple(x.shape)}, expected {expected}")


def validate_sample(sample: Mapping, batched: bool = False, check_meta: bool = True) -> int:
    """Validate a dataset sample (or a collated batch). Returns T."""
    missing = [k for k in SAMPLE_SPEC if k not in sample]
    if missing:
        raise ContractError(f"sample is missing keys: {missing}")
    rgb = sample["rgb"]
    T = rgb.shape[1] if batched else rgb.shape[0]
    if T < 2:
        raise ContractError(f"sequence length T={T}; need at least 2 frames")
    leading = (rgb.shape[0],) if batched else ()
    for key, spec in SAMPLE_SPEC.items():
        check_tensor(key, sample[key], spec, {"T": T}, leading)
    if check_meta and not batched:
        meta = sample.get("meta")
        if meta is None:
            raise ContractError("sample is missing 'meta'")
        missing_meta = [k for k in SAMPLE_META_KEYS if k not in meta]
        if missing_meta:
            raise ContractError(f"sample['meta'] is missing keys: {missing_meta}")
    return T


def validate_step_output(out: Mapping, batch_size: int, num_tokens: int = MEMORY_TOKENS,
                         dim: int = MEMORY_DIM, check_values: bool = True) -> None:
    """Validate the dict returned by model.forward_step()."""
    missing = [k for k in STEP_OUTPUT_SPEC if k not in out]
    if missing:
        raise ContractError(f"model output is missing keys: {missing}")
    sizes = {"B": batch_size, "K": num_tokens, "D": dim}
    for key, spec in STEP_OUTPUT_SPEC.items():
        check_tensor(key, out[key], spec, sizes)
    if check_values:
        check_output_values(out)


def validate_sequence_output(out: Mapping, batch_size: int, seq_len: int,
                             num_tokens: int = MEMORY_TOKENS, dim: int = MEMORY_DIM,
                             check_values: bool = True) -> None:
    """Validate the dict returned by model.forward_sequence()."""
    missing = [k for k in STEP_OUTPUT_SPEC if k not in out]
    if missing:
        raise ContractError(f"model output is missing keys: {missing}")
    sizes = {"B": batch_size, "K": num_tokens, "D": dim}
    for key, spec in STEP_OUTPUT_SPEC.items():
        if key == "memory":
            check_tensor(key, out[key], spec, sizes)
            continue
        # insert T after B
        seq_spec = TensorSpec((spec.shape[0], seq_len) + spec.shape[1:], spec.dtype,
                              spec.description)
        check_tensor(key, out[key], seq_spec, sizes)
    if check_values:
        check_output_values(out)


def check_output_values(out: Mapping, atol: float = 1e-3) -> None:
    """Physical sanity checks shared by tests and the Phase 2 integration week."""
    for key in ("depth", "rotation", "translation_direction", "translation_magnitude", "memory"):
        if not bool(torch.isfinite(out[key]).all()):
            raise ContractError(f"{key} contains NaN or inf")
    if bool((out["depth"] < 0).any()):
        raise ContractError("depth has negative values")
    if bool((out["translation_magnitude"] < 0).any()):
        raise ContractError("translation_magnitude has negative values")
    norms = torch.linalg.vector_norm(out["translation_direction"], dim=-1)
    if not bool(((norms - 1.0).abs() < atol).all()):
        raise ContractError("translation_direction is not unit length")
    R = out["rotation"]
    eye = torch.eye(3, dtype=R.dtype, device=R.device)
    orth_err = (R.transpose(-1, -2) @ R - eye).abs().amax()
    if float(orth_err) > atol:
        raise ContractError(f"rotation is not orthonormal (max error {float(orth_err):.2e})")
    if bool((torch.linalg.det(R) < 0).any()):
        raise ContractError("rotation has det < 0 (reflection)")


# ---------------------------------------------------------------------------
# 5. Random examples (for other members' tests and dummy pipelines)
# ---------------------------------------------------------------------------

def random_sample(T: int = 4, seed: Optional[int] = 0) -> dict:
    """A sample that satisfies the contract, with random but valid values."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    from tinystream.common import geometry  # local import avoids a cycle

    def rand(*shape):
        return torch.rand(*shape, generator=g)

    rot = geometry.rotation_6d_to_matrix(torch.randn(T - 1, 6, generator=g))
    t_rel = torch.randn(T - 1, 3, generator=g) * 0.2
    direction, mag, dir_mask = geometry.translation_to_direction_magnitude(t_rel)
    K = geometry.intrinsics_from_hfov(IMAGE_WIDTH, IMAGE_HEIGHT, 90.0).expand(T, 3, 3).clone()
    frames = torch.arange(T, dtype=torch.int64)
    depth = rand(T, 1, DEPTH_SIZE, DEPTH_SIZE) * 5 + 0.1
    return {
        "rgb": rand(T, 3, IMAGE_HEIGHT, IMAGE_WIDTH),
        "depth_metric": depth,
        "depth_mask": torch.ones(T, 1, DEPTH_SIZE, DEPTH_SIZE, dtype=torch.bool),
        "teacher_depth": depth / 3.0,
        "teacher_depth_mask": torch.ones(T, 1, DEPTH_SIZE, DEPTH_SIZE, dtype=torch.bool),
        "teacher_depth_conf": torch.ones(T, 1, DEPTH_SIZE, DEPTH_SIZE),
        "teacher_rotation": rot.clone(),
        "teacher_translation_dir": direction.clone(),
        "gt_rotation": rot,
        "gt_translation_dir": direction,
        "gt_translation_mag": mag,
        "pose_mask": torch.ones(T - 1, dtype=torch.bool),
        "dir_mask": dir_mask,
        "camera_intrinsics": K,
        "frame_indices": frames,
        "pair_indices": torch.stack([frames[:-1], frames[1:]], dim=-1),
        "meta": {
            "episode_id": "ep_000",
            "scene_id": "dummy_scene",
            "split": "train",
            "contract_version": CONTRACT_VERSION,
            "teacher_checkpoint": "facebook/VGGT-1B",
            "teacher_window": 8,
            "original_resolution": (480, 640),
            "processed_resolution": (IMAGE_HEIGHT, IMAGE_WIDTH),
        },
    }


def random_step_output(B: int = 2, K: int = MEMORY_TOKENS, D: int = MEMORY_DIM,
                       first_frame: bool = False, seed: Optional[int] = 0) -> dict:
    """A forward_step() output that satisfies the contract."""
    g = torch.Generator().manual_seed(seed) if seed is not None else None
    from tinystream.common import geometry

    direction = torch.randn(B, 3, generator=g)
    direction = direction / torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
    return {
        "depth": torch.rand(B, 1, DEPTH_SIZE, DEPTH_SIZE, generator=g) * 5 + 0.1,
        "rotation": geometry.rotation_6d_to_matrix(torch.randn(B, 6, generator=g)),
        "translation_direction": direction,
        "translation_magnitude": torch.rand(B, 1, generator=g),
        "pose_valid": torch.full((B,), not first_frame, dtype=torch.bool),
        "memory": torch.randn(B, K, D, generator=g),
    }
