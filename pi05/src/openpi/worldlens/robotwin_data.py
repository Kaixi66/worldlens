"""RoboTwin HDF5 data for pi0.5 (+ WorldLens paths), reusing WorldLens's dataset and sampler code.

Data layout (same as WorldLens / LiLa-WAM):
    <root>/<task>/demo_{clean,randomized}/data/episode<N>.hdf5
    <root>/<task>/demo_{clean,randomized}/instructions/episode<N>.json   (language prompts)

pi0.5 sample (RoboTwin `policy/pi05` convention, matches its deploy code):
    state   = joint_action/vector[t]                       (14)
    actions = joint_action/vector[t+1 : t+1+H] (clamped)   (H, 14)
    images  = head_camera -> cam_high, left_camera -> cam_left_wrist, right_camera -> cam_right_wrist
    prompt  = a random "seen" instruction of the episode

WorldLens (when enabled): WorldLens's own `RobotWinTaskDataset.__getitem__` samples the interval, the
same-episode negatives and loads the head-camera evolution frames at 320x240 (ImageNet-normalized).
"""

from __future__ import annotations

from collections.abc import Callable
import json
import logging
import os
import pathlib
import random
import sys

import h5py
import numpy as np

# The pi0.5 port reuses the LiLa WorldLens dataset/sampler code (<repo>/lila) so that episodes, anchors and
# negatives are sampled exactly as in the LiLa experiments.
WORLDLENS_LILA_ROOT = os.environ.get(
    "WORLDLENS_LILA_ROOT", str(pathlib.Path(__file__).resolve().parents[4] / "lila"))
if WORLDLENS_LILA_ROOT not in sys.path:
    sys.path.insert(0, WORLDLENS_LILA_ROOT)

from dataloader.dataset import RobotWinTaskDataset  # noqa: E402

from openpi.worldlens.config import WorldLensConfig  # noqa: E402

logger = logging.getLogger(__name__)

CAMERAS = {"head_camera": "cam_high", "left_camera": "cam_left_wrist", "right_camera": "cam_right_wrist"}
WORLDLENS_ITEM_KEYS = {
    "task_name",
    "evolution_pixel_values",
    "evolution_start",
    "evolution_scale",
    "evolution_episode_uid",
    "evolution_absolute_start",
    "evolution_observation_start",
    "same_episode_negative_starts",
    "same_episode_negative_pixel_values",
}


class RoboTwinPi05Dataset(RobotWinTaskDataset):
    def __init__(
        self,
        dataset_dir: str,
        *,
        action_horizon: int = 50,
        data_mode: str = "both",
        worldlens: WorldLensConfig | None = None,
        image_size: tuple[int, int] = (320, 240),
        instruction_type: str = "seen",
    ):
        use_worldlens = worldlens is not None and worldlens.enabled
        worldlens = worldlens or WorldLensConfig(enabled=False)
        super().__init__(
            dataset_dir=dataset_dir,
            data_mode=data_mode,
            indices_config={
                "state_indices": [0],
                "camera_indices": [0],
                "action_indices": list(range(action_horizon)),
            },
            camera_names=list(CAMERAS),
            image_size=tuple(image_size),
            use_worldlens=use_worldlens,
            worldlens_scales=list(worldlens.scales),
            worldlens_sample_ratio=worldlens.anchor_ratio,
            worldlens_num_same_episode_negatives=worldlens.num_same_episode_negatives,
            worldlens_negative_exclusion_multiplier=worldlens.negative_exclusion_multiplier,
        )
        self.action_horizon = int(action_horizon)
        self.instruction_type = instruction_type
        self._instructions: dict[str, list[str]] = {}
        self._extra: dict | None = None
        self.pi_transform: Callable[[dict], dict] | None = None

    # -- HDF5 loading: keep WorldLens's reads, add qpos chunk + all three cameras ----------------
    def _load_hdf5_data(self, hdf5_path, query_indices):
        data = super()._load_hdf5_data(hdf5_path, query_indices)
        anchor = int(query_indices["state"][0])
        with h5py.File(hdf5_path, "r") as root:
            joints = np.asarray(root["joint_action"]["vector"][:], dtype=np.float32)
        last = joints.shape[0] - 1
        rows = np.minimum(np.arange(anchor + 1, anchor + 1 + self.action_horizon), last)
        missing = [cam for cam in CAMERAS if cam not in data["frame"]]
        if missing:
            raise KeyError(f"{hdf5_path} lacks cameras {missing}")
        self._extra = {
            "state": joints[anchor],
            "actions": joints[rows],
            "images": {CAMERAS[cam]: np.ascontiguousarray(data["frame"][cam][0].transpose(2, 0, 1))
                       for cam in CAMERAS},  # CHW uint8, as RoboTwin's pi05 deploy feeds them
            "prompt": self._prompt(hdf5_path),
        }
        return data

    def _prompt(self, hdf5_path: str) -> str:
        texts = self._instructions.get(hdf5_path)
        if texts is None:
            path = pathlib.Path(hdf5_path)
            texts = []
            # The WorldLens subset is a symlink view of data/*.hdf5 only; instructions live next to the real file.
            for base in (path, pathlib.Path(os.path.realpath(path))):
                inst = base.parent.parent / "instructions" / f"{base.stem}.json"
                if inst.exists():
                    content = json.loads(inst.read_text())
                    texts = list(content.get(self.instruction_type) or content.get("seen") or [])
                    break
            if not texts:  # fall back to the task name
                task = path.parent.parent.parent.name
                texts = [task.replace("_", " ")]
            self._instructions[hdf5_path] = texts
        return random.choice(texts)

    def __getitem__(self, idx):
        item = super().__getitem__(idx)
        extra, self._extra = self._extra, None
        if extra is None:
            raise RuntimeError("pi0.5 fields were not loaded")
        pi_sample = {k: extra[k] for k in ("images", "state", "actions", "prompt")}
        if self.pi_transform is not None:
            pi_sample = self.pi_transform(pi_sample)
        worldlens = {k: v for k, v in item.items() if k in WORLDLENS_ITEM_KEYS}
        return {"pi": pi_sample, "worldlens": worldlens}
