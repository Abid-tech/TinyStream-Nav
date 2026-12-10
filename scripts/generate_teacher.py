"""Generate VGGT teacher labels for every episode (Phase 1, Part B).

Usage (from the repo root):
    python scripts/generate_teacher.py --config configs/teacher.yaml
    python scripts/generate_teacher.py --config configs/teacher.yaml --limit 1      # quick test
    python scripts/generate_teacher.py --config configs/teacher.yaml --episodes episode_000001

Resumable: episodes whose cache file already exists are skipped unless
overwrite: true. Each episode is written atomically.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tinystream.data import teacher as TCH  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/teacher.yaml")
    ap.add_argument("--episodes", nargs="*", help="only these episode ids")
    ap.add_argument("--limit", type=int, default=None, help="process at most N episodes")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    tcfg, dcfg = cfg["teacher"], cfg["data"]
    episodes_dir = Path(dcfg["episodes_dir"])
    output_dir = dcfg["output_dir"]
    overwrite = bool(dcfg.get("overwrite", False))

    episode_ids = sorted(p.name for p in episodes_dir.iterdir() if (p / "rgb").is_dir())
    if args.episodes:
        episode_ids = [e for e in episode_ids if e in set(args.episodes)]
    if args.limit:
        episode_ids = episode_ids[: args.limit]
    if not episode_ids:
        sys.exit(f"No episodes with an rgb/ folder found in {episodes_dir}")

    todo = [e for e in episode_ids if overwrite or not TCH.is_cached(output_dir, e)]
    print(f"{len(episode_ids)} episodes found, {len(todo)} to process, "
          f"{len(episode_ids) - len(todo)} already cached")
    if not todo:
        return

    device = tcfg.get("device", "cuda")
    if device == "cuda" and not torch.cuda.is_available():
        sys.exit("CUDA not available. Use a GPU runtime (e.g. Colab: Runtime > Change runtime type > GPU).")

    print(f"Loading VGGT from {tcfg['checkpoint']} ...")
    model = TCH.VGGTTeacher(tcfg["checkpoint"], device=device, dtype=tcfg.get("dtype", "auto"))
    print(f"Loaded. dtype={model.dtype}, window W={tcfg['window']}")

    timing = {}
    for i, ep in enumerate(todo, 1):
        rgb_paths = sorted(str(p) for p in (episodes_dir / ep / "rgb").glob("*.png"))
        images = TCH.load_episode_images(rgb_paths)           # [N, 3, H, W] in [0, 1]
        print(f"[{i}/{len(todo)}] {ep}: {len(rgb_paths)} frames, VGGT input {tuple(images.shape[-2:])}")
        tic = time.perf_counter()
        result = TCH.run_teacher_on_episode(images, model, window=int(tcfg["window"]),
                                            log_every=int(tcfg.get("log_every", 0)))
        info = TCH.TeacherRunInfo(checkpoint=tcfg["checkpoint"], window=int(tcfg["window"]),
                                  dtype=str(model.dtype), input_hw=tuple(images.shape[-2:]))
        path = TCH.save_episode_cache(output_dir, ep, result, info)
        sec = time.perf_counter() - tic
        timing[ep] = {"frames": len(rgb_paths), "seconds": round(sec, 1),
                      "mean_s_per_window": float(result["seconds_per_window"].mean())}
        print(f"    saved {path} in {sec:.1f} s "
              f"({timing[ep]['mean_s_per_window']:.2f} s/window)")
        if torch.cuda.is_available():
            print(f"    peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")

    summary = Path(output_dir) / "timing.json"
    old = json.loads(summary.read_text()) if summary.exists() else {}
    old.update(timing)
    summary.write_text(json.dumps(old, indent=2))
    total_frames = sum(v["frames"] for v in old.values())
    total_sec = sum(v["seconds"] for v in old.values())
    if total_frames:
        print(f"Done. {total_frames} frames in {total_sec:.0f} s "
              f"= {total_sec / total_frames:.2f} s per frame (window W={tcfg['window']}).")


if __name__ == "__main__":
    main()
