"""RoboTwin data for the JAX pi0.5(+WorldLens) trainer: fixed-shape batches.

Each global batch of B samples is drawn uniformly over frames (same as openpi). Exactly A of them are
WorldLens anchors (static shapes for jit), chosen without replacement among samples whose episode has room
for an L-step path, with probability proportional to WorldLens's own task -> episode balanced per-frame
weights for that scale (`_worldlens_episode_probabilities_by_scale`). All anchors of a batch share one scale L
(WorldLens `batch_uniform`, a random permutation of the scales cycled batch by batch).

Per anchor: positive path frames [t+s, t+s+L] (head camera), one same-episode path >= 2L away when the
episode allows, cross-episode candidates = up to 4 other anchors of the batch from other episodes
(unique (episode, start)), sampled on the host. Paths are zero-padded to max_scale + 1 frames.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from openpi.worldlens.config import WorldLensConfig
from openpi.worldlens.robotwin_data import RoboTwinPi05Dataset


class RoboTwinPi05JaxDataset(RoboTwinPi05Dataset):
    """Requests are (index, scale, is_anchor). Non-anchors never load WorldLens frames."""

    def __init__(self, *args, worldlens: WorldLensConfig | None = None, anchors_ratio: float = 0.125, **kwargs):
        if worldlens is not None and worldlens.enabled:
            # Only the *relative* per-episode weights are used; the ratio just has to keep them below 1.
            worldlens = dataclasses_replace(worldlens, anchor_ratio=anchors_ratio)
        super().__init__(*args, worldlens=worldlens, **kwargs)
        self._force_worldlens = False

    def _sample_worldlens_interval(self, local_anchor_idx, total_frames, episode_idx=None, forced_scale=None):
        if not (self.use_worldlens and self._force_worldlens):
            return None
        scale = int(forced_scale)
        max_transition = min(self.chunk_size - 1, total_frames - 1 - local_anchor_idx)
        if scale > max_transition:
            return None
        return random.randint(0, max_transition - scale), scale

    def _load_hdf5_data(self, hdf5_path, query_indices):
        data = super()._load_hdf5_data(hdf5_path, query_indices)
        # keep raw uint8 HWC frames (WorldLens's __getitem__ only returns ImageNet-normalized float copies)
        self._worldlens_raw = {"evolution_uint8": data.get("evolution_frames"), "same_uint8": data.get("same_episode_frames")}
        return data

    def __getitem__(self, request):
        index, scale, anchor = request
        self._force_worldlens = bool(anchor)
        self._worldlens_raw = None
        try:
            item = super().__getitem__((int(index), int(scale)))
        finally:
            self._force_worldlens = False
        raw, self._worldlens_raw = self._worldlens_raw, None
        worldlens = item["worldlens"]
        if worldlens.get("evolution_pixel_values") is not None:
            # replace WorldLens's float32 copies by the raw uint8 frames (4x less inter-process traffic)
            worldlens["evolution_pixel_values"] = True
            worldlens.pop("same_episode_negative_pixel_values", None)
            item["worldlens_raw"] = raw
        return item

    def eligible(self, indices: np.ndarray, scale: int) -> tuple[np.ndarray, np.ndarray]:
        """For global sample indices: (eligible mask, WorldLens per-frame balancing weight)."""
        frames = self.valid_indices[indices]
        ep = np.searchsorted(self._ep_end_bounds, frames, side="right")
        starts = np.array([self.episode_metadata[e]["global_start"] for e in ep])
        lengths = np.array([self.episode_metadata[e]["length"] for e in ep])
        local = frames - starts
        max_transition = np.minimum(self.chunk_size - 1, lengths - 1 - local)
        weight = self._worldlens_episode_probabilities_by_scale[scale][ep]
        return max_transition >= scale, weight


def dataclasses_replace(cfg, **kw):
    import dataclasses

    return dataclasses.replace(cfg, **kw)


class FixedAnchorBatchSampler(torch.utils.data.Sampler):
    """Yields lists of (index, scale, is_anchor) for one global batch; deterministic given the seed."""

    def __init__(self, dataset: RoboTwinPi05JaxDataset, batch_size: int, anchors: int, scales, seed: int,
                 worldlens_enabled: bool):
        self.dataset, self.batch_size, self.anchors = dataset, int(batch_size), int(anchors)
        self.scales = tuple(int(s) for s in scales)
        self.worldlens_enabled = worldlens_enabled
        self.rng = np.random.default_rng(seed)
        self._scale_cycle: list[int] = []

    def __len__(self):
        return len(self.dataset) // self.batch_size

    def _next_scale(self) -> int:
        if not self._scale_cycle:
            self._scale_cycle = list(self.rng.permutation(self.scales))
        return int(self._scale_cycle.pop(0))

    def __iter__(self):
        perm = self.rng.permutation(len(self.dataset))
        for b in range(len(self)):
            idx = perm[b * self.batch_size : (b + 1) * self.batch_size]
            scale = self._next_scale()
            anchor = np.zeros(len(idx), dtype=bool)
            if self.worldlens_enabled:
                ok, w = self.dataset.eligible(idx, scale)
                cand = np.flatnonzero(ok & (w > 0))
                k = min(self.anchors, len(cand))
                if k:
                    p = w[cand] / w[cand].sum()
                    anchor[self.rng.choice(cand, size=k, replace=False, p=p)] = True
            yield [(int(i), scale, bool(a)) for i, a in zip(idx, anchor)]


def make_collate(worldlens: WorldLensConfig | None, anchors: int, image_hw: tuple[int, int], seed: int):
    """Returns a picklable collate fn producing {"pi": tree of numpy, "worldlens": dict of fixed-shape numpy}."""
    return _Collate(worldlens, anchors, image_hw, seed)


class _Collate:
    def __init__(self, worldlens, anchors, image_hw, seed):
        self.worldlens, self.anchors, self.image_hw, self.seed = worldlens, anchors, image_hw, seed

    def __call__(self, items):
        pi = _stack([it["pi"] for it in items])
        if self.worldlens is None or not self.worldlens.enabled:
            return {"pi": pi}
        cfg, A = self.worldlens, self.anchors
        T = cfg.max_scale
        h, w = self.image_hw
        rng = np.random.default_rng((self.seed * 1_000_003 + os.getpid() + random.getrandbits(32)) % 2**63)
        frames = np.zeros((A, 2, T + 1, h, w, 3), dtype=np.uint8)
        row = np.zeros(A, np.int32)
        start = np.zeros(A, np.int32)
        anchor_valid = np.zeros(A, bool)
        same_valid = np.zeros(A, bool)
        uids, abs_starts = [None] * A, [None] * A
        scale = 1
        k = 0
        for r, it in enumerate(items):
            lv = it["worldlens"]
            if lv.get("evolution_pixel_values") is None:
                continue
            if k >= A:
                raise RuntimeError("More WorldLens anchors than the static anchor budget")
            scale = int(lv["evolution_scale"])
            pos = it["worldlens_raw"]["evolution_uint8"]
            frames[k, 0, : scale + 1] = pos
            same = it["worldlens_raw"]["same_uint8"]
            if same is not None and len(same) >= scale + 1:
                frames[k, 1, : scale + 1] = same[: scale + 1]
                same_valid[k] = True
            row[k], start[k], anchor_valid[k] = r, int(lv["evolution_start"]), True
            uids[k], abs_starts[k] = lv["evolution_episode_uid"], int(lv["evolution_absolute_start"])
            k += 1
        K = cfg.num_cross_episode_negatives
        cross_idx = np.zeros((A, K), np.int32)
        cross_valid = np.zeros((A, K), bool)
        for i in range(k):
            unique = {}
            for j in range(k):
                if uids[j] != uids[i]:
                    unique.setdefault((uids[j], abs_starts[j]), j)
            cands = list(unique.values())
            pick = rng.permutation(len(cands))[:K]
            cross_idx[i, : len(pick)] = [cands[p] for p in pick]
            cross_valid[i, : len(pick)] = True
        worldlens = {
            "worldlens_frames": frames, "worldlens_row": row, "worldlens_start": start, "worldlens_scale": np.int32(scale),
            "worldlens_anchor_valid": anchor_valid, "worldlens_same_valid": same_valid,
            "worldlens_cross_idx": cross_idx, "worldlens_cross_valid": cross_valid,
        }
        return {"pi": pi, "worldlens": worldlens}


def _stack(items):
    first = items[0]
    if isinstance(first, dict):
        return {k: _stack([it[k] for it in items]) for k in first}
    return np.stack([np.asarray(x) for x in items], axis=0)
