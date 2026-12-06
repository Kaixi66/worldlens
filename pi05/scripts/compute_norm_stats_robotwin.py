"""Normalization stats for the RoboTwin HDF5 subset, in openpi format.

Like openpi's `compute_norm_stats.py`, stats are taken after the repack + data transforms
(AlohaInputs + DeltaActions), i.e. on exactly what `Normalize` sees during training.
Only joint vectors are read (no image decoding), so all frames are used.

    python scripts/compute_norm_stats_robotwin.py --config pi05_robotwin50 --data-dir $ROBOTWIN_DATA
"""

from __future__ import annotations

import dataclasses
import os
import pathlib

import h5py
import numpy as np
import tqdm
import tyro

import openpi.shared.normalize as _normalize
import openpi.training.config as _config
import openpi.transforms as _transforms

TASK_SETS = {
    "10": (
        "adjust_bottle", "grab_roller", "hanging_mug", "move_stapler_pad", "open_microwave",
        "press_stapler", "scan_object", "stack_blocks_two", "stamp_seal", "turn_switch",
    ),
}


@dataclasses.dataclass
class Args:
    config: str = "pi05_robotwin50"
    data_dir: str = os.environ.get("ROBOTWIN_DATA", "data/robotwin50")
    task_set: str = "50"
    data_mode: str = "clean"
    stride: int = 1


def episodes(root: pathlib.Path, task_set: str, data_mode: str):
    tasks = TASK_SETS.get(task_set)  # "50": every task directory under root
    splits = ["demo_clean", "demo_randomized"] if data_mode == "both" else [f"demo_{data_mode}"]
    for task_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        if task_dir.name.startswith(".") or (tasks is not None and task_dir.name not in tasks):
            continue
        for split in splits:
            yield from sorted((task_dir / split / "data").glob("episode*.hdf5"))


def main(args: Args):
    cfg = _config.get_config(args.config)
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    transform = _transforms.compose([*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs])
    horizon = cfg.model.action_horizon
    dummy = np.zeros((3, 8, 8), dtype=np.uint8)
    stats = {"state": _normalize.RunningStats(), "actions": _normalize.RunningStats()}

    files = list(episodes(pathlib.Path(args.data_dir), args.task_set, args.data_mode))
    if not files:
        raise FileNotFoundError(f"No episodes under {args.data_dir}")
    for path in tqdm.tqdm(files, desc="episodes"):
        with h5py.File(path, "r") as root:
            joints = np.asarray(root["joint_action"]["vector"][:], dtype=np.float32)
        last = len(joints) - 1
        states, chunks = [], []
        for t in range(0, len(joints), args.stride):
            rows = np.minimum(np.arange(t + 1, t + 1 + horizon), last)
            out = transform({"images": {"cam_high": dummy}, "state": joints[t], "actions": joints[rows]})
            states.append(out["state"])
            chunks.append(out["actions"])
        stats["state"].update(np.stack(states))
        stats["actions"].update(np.concatenate(chunks))

    norm_stats = {k: v.get_statistics() for k, v in stats.items()}
    out_dir = pathlib.Path(cfg.data.assets.assets_dir or cfg.assets_dirs) / data_config.asset_id
    _normalize.save(out_dir, norm_stats)
    print(f"{len(files)} episodes -> {out_dir / 'norm_stats.json'}")


if __name__ == "__main__":
    main(tyro.cli(Args))
