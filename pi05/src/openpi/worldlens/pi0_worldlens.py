"""pi0.5 + WorldLens in JAX: `Pi0WorldLens` = openpi `Pi0` + trainable WorldLens modules under `worldlens/`.

* Inference (`sample_actions`) is inherited unchanged; WorldLens modules are never called.
* `compute_loss_worldlens` is `Pi0.compute_loss` that also returns the action-expert outputs that feed
  `action_out_proj` (already final-normed by the Gemma expert's adaRMS norm) and adds the WorldLens loss.
* The frozen DINOv3 is NOT part of the model state; its params are passed in per step.
"""

from __future__ import annotations

import dataclasses

import re

import flax.nnx as nnx
import flax.traverse_util
import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi.worldlens import jax_dinov3
from openpi.worldlens import jax_worldlens
from openpi.worldlens.config import WorldLensConfig
from openpi.models import model as _model
from openpi.models import pi0 as _pi0
from openpi.models import pi0_config
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
from openpi.shared import download
from openpi.training import weight_loaders


@dataclasses.dataclass(frozen=True)
class Pi0WorldLensConfig(pi0_config.Pi0Config):
    worldlens: WorldLensConfig = dataclasses.field(default_factory=WorldLensConfig)
    dino_dim: int = 1024  # DINOv3 ViT-L/16 hidden size

    @override
    def create(self, rng: at.KeyArrayLike) -> Pi0WorldLens:
        return Pi0WorldLens(self, rngs=nnx.Rngs(rng))


class Pi0WorldLens(_pi0.Pi0):
    def __init__(self, config: Pi0WorldLensConfig, rngs: nnx.Rngs):
        super().__init__(config, rngs)
        self.worldlens_cfg = config.worldlens
        width = _gemma.get_config(config.action_expert_variant).width
        self.worldlens = jax_worldlens.WorldLensModules(config.worldlens, width, config.dino_dim, rngs)

    def compute_loss_worldlens(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        worldlens_batch: dict,
        dino_params: dict,
        dino_cfg: jax_dinov3.DinoConfig,
        worldlens_lambda: jax.Array,
        *,
        train: bool = False,
    ) -> tuple[jax.Array, dict]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(observation, x_t, time)
        input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
        ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
        attn_mask = _pi0.make_attn_mask(input_mask, ar_mask)
        positions = jnp.cumsum(input_mask, axis=1) - 1
        (_, suffix_out), _ = self.PaliGemma.llm(
            [prefix_tokens, suffix_tokens], mask=attn_mask, positions=positions, adarms_cond=[None, adarms_cond]
        )
        action_hidden = suffix_out[:, -self.action_horizon :]
        v_t = self.action_out_proj(action_hidden)
        flow_loss = jnp.mean(jnp.square(v_t - u_t))

        # Frozen world targets: [A, 2, T+1, H, W, 3] uint8 -> DINO patches, no gradient.
        frames = worldlens_batch["worldlens_frames"]
        a, two, f = frames.shape[:3]
        pixels = jax_dinov3.normalize_uint8(frames.reshape(a * two * f, *frames.shape[3:]))
        feats = jax_dinov3.patch_features(dino_params, dino_cfg, pixels, layer=self.worldlens_cfg.dino_layer)
        feats = jax.lax.stop_gradient(feats).reshape(a, two, f, *feats.shape[1:])
        worldlens_loss, info = jax_worldlens.worldlens_loss(self.worldlens, self.worldlens_cfg, action_hidden, feats, worldlens_batch)
        info = {**info, "flow_loss": flow_loss, "worldlens_lambda": worldlens_lambda}
        return flow_loss + worldlens_lambda * worldlens_loss, info


@dataclasses.dataclass(frozen=True)
class CheckpointWeightLoaderWithWorldLens(weight_loaders.WeightLoader):
    """`CheckpointWeightLoader` that keeps the freshly initialized `worldlens/...` params (and LoRA, as upstream)."""

    params_path: str

    def load(self, params: at.Params) -> at.Params:
        loaded = _model.restore_params(download.maybe_download(self.params_path), restore_type=np.ndarray)
        return _merge_params(loaded, params, missing_regex=".*lora.*|worldlens/.*")


def _merge_params(loaded_params: at.Params, params: at.Params, *, missing_regex: str) -> at.Params:
    """openpi `weight_loaders._merge_params`, but on tuple paths.

    The WorldLens Q-Former keeps its decoder layers in a Python list, so its parameter paths contain integer keys,
    which openpi's `flatten_dict(..., sep="/")` cannot join. Same semantics: take every loaded weight that exists in
    the reference (cast to its dtype), then fill the reference weights whose "/"-joined path matches `missing_regex`.
    """
    flat_ref = flax.traverse_util.flatten_dict(params)
    flat_loaded = flax.traverse_util.flatten_dict(loaded_params)
    result = {}
    for k, v in flat_loaded.items():
        if k in flat_ref:
            result[k] = v.astype(flat_ref[k].dtype) if v.dtype != flat_ref[k].dtype else v
    flat_loaded.clear()
    pattern = re.compile(missing_regex)
    for k, v in flat_ref.items():
        if k not in result and pattern.fullmatch("/".join(map(str, k))):
            result[k] = v
    return flax.traverse_util.unflatten_dict(result)
