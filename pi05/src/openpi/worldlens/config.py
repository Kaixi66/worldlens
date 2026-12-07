"""WorldLens hyper-parameters (framework-free, importable from openpi's JAX config)."""

from __future__ import annotations

import dataclasses
import os


@dataclasses.dataclass(frozen=True)
class WorldLensConfig:
    enabled: bool = True
    # Loss weight after warmup (WorldLens V7.12: 0.01; V7.20: 0.005) and linear warmup fraction of optimizer steps.
    lambda_worldlens: float = 0.01
    warmup_ratio: float = 0.05
    temperature: float = 0.07
    scales: tuple[int, ...] = (1, 2, 4, 8, 16)
    # Exact number of WorldLens anchors per global batch (static shapes). None -> `resolve_anchors`:
    # max(round(batch_size * anchor_ratio), min_anchors_per_batch).
    # Cross-episode negatives are the positive world paths of the *other* anchors in the batch, so V7.12's
    # 4 cross-episode negatives need >= 5 anchors from distinct episodes. LiLa (batch 128, ratio 1/8) has ~16
    # anchors; at pi0.5's batch 32 the ratio alone would give 4 anchors = only 3 cross negatives. The floor of 8
    # restores 1 positive + 1 same-episode + 4 cross-episode candidates (and divides 1/2/4/8 GPUs).
    anchors_per_batch: int | None = None
    anchor_ratio: float = 0.125
    min_anchors_per_batch: int = 8
    sampling_balance: str = "task_episode"
    num_same_episode_negatives: int = 1
    num_cross_episode_negatives: int = 4
    negative_exclusion_multiplier: int = 2
    # World encoder.
    # Local HF-format DINOv3 ViT-L/16 directory (config.json + model.safetensors).
    dino_path: str = os.environ.get("DINO_MODEL", "checkpoints/dinov3-vitl16-pretrain-lvd1689m")
    dino_layer: int = -4
    dino_encode_batch: int = 64
    dino_image_size: tuple[int, int] = (320, 240)  # (W, H), multiples of 16
    residual_dim: int = 128
    qformer_hidden_dim: int = 256
    qformer_num_queries: int = 8
    qformer_query_dim: int = 16
    qformer_num_layers: int = 2
    qformer_num_heads: int = 4
    time_channel: bool = True
    signature_rho: float = 1.0
    # WorldLens modules are trained from scratch; their LR = policy LR x this factor (same schedule).
    lr_scale: float = 4.0

    @property
    def max_scale(self) -> int:
        return max(self.scales)

    def resolve_anchors(self, batch_size: int) -> int:
        if self.anchors_per_batch is not None:
            return int(self.anchors_per_batch)
        return max(round(batch_size * self.anchor_ratio), self.min_anchors_per_batch)
