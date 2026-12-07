"""WorldLens objective (V7.12 by default) in flax nnx / JAX (static shapes).

Same objective as the LiLa implementation (`lila/models/vla_model_fm.py`) with `episode_balanced` negatives,
FiLM off and `reuse_world_signatures` (V7.12; V7.20 only changes the loss weight):
  world   frozen DINOv3 layer -4 patches -> Q-Former (8 ordered queries x 16) -> latent state Y_t (FP32),
          increments Y_{t+1} - Y_t;
  action  final-normed action-expert outputs (input of action_out_proj) -> MLP -> 128-d increments;
  both    + 1/L time channel -> depth-2 log-signature -> graded-soft scale (rho=1; level 2 zeroed at L=1);
  score   -||a - w||^2; InfoNCE (tau=0.07) over [positive, 1 same-episode path (>= 2L away),
          <= 4 positive paths of other episodes in the batch], mean over scored anchors.

Static shapes: every batch has exactly A anchors and every path is padded to max_scale + 1 frames.
Padded increments are set to exactly zero (and their time channel to zero). Zero increments leave both
log-signature levels unchanged (level 1 is a sum; every level-2 term has an increment factor), so padding
is exact rather than approximate. One compiled train step serves all scales.
"""

from __future__ import annotations

import functools
import math

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from openpi.worldlens.config import WorldLensConfig


# Initializers must be the *same* Python objects across model constructions: nnx stores them in the graphdef,
# and openpi compares the graphdef of `jax.eval_shape(init)` with the real init's (fresh closures never compare equal).
_XAVIER = jax.nn.initializers.xavier_uniform()


@functools.lru_cache(maxsize=None)
def _torch_uniform_init(in_f: int):
    """U(-1/sqrt(fan_in), 1/sqrt(fan_in)), cached per fan_in."""
    bound = 1.0 / math.sqrt(in_f)
    uniform = jax.nn.initializers.uniform(2 * bound)

    def init(key, shape, dtype=jnp.float32):
        return uniform(key, shape, dtype) - bound

    return init


def _torch_linear(in_f: int, out_f: int, rngs: nnx.Rngs, *, zero_bias: bool = False) -> nnx.Linear:
    """nn.Linear-style init: U(-1/sqrt(fan_in), 1/sqrt(fan_in)) for kernel and bias."""
    init = _torch_uniform_init(in_f)
    return nnx.Linear(in_f, out_f, kernel_init=init,
                      bias_init=jax.nn.initializers.zeros if zero_bias else init, rngs=rngs)


class _MultiHeadAttention(nnx.Module):
    """torch.nn.MultiheadAttention (batch_first, no dropout): xavier-uniform in-proj, zero biases."""

    def __init__(self, dim: int, heads: int, rngs: nnx.Rngs):
        self.heads, self.head_dim = heads, dim // heads
        xavier = _XAVIER
        self.q = nnx.Linear(dim, dim, kernel_init=xavier, bias_init=jax.nn.initializers.zeros, rngs=rngs)
        self.k = nnx.Linear(dim, dim, kernel_init=xavier, bias_init=jax.nn.initializers.zeros, rngs=rngs)
        self.v = nnx.Linear(dim, dim, kernel_init=xavier, bias_init=jax.nn.initializers.zeros, rngs=rngs)
        self.out = _torch_linear(dim, dim, rngs, zero_bias=True)

    def __call__(self, x, memory):
        b, tq, d = x.shape

        def split(t):
            return t.reshape(b, t.shape[1], self.heads, self.head_dim)

        q, k, v = split(self.q(x)), split(self.k(memory)), split(self.v(memory))
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / math.sqrt(self.head_dim)
        attn = jax.nn.softmax(logits.astype(jnp.float32), axis=-1).astype(v.dtype)
        return self.out(jnp.einsum("bhqk,bkhd->bqhd", attn, v).reshape(b, tq, d))


class _DecoderLayer(nnx.Module):
    """torch.nn.TransformerDecoderLayer(norm_first=True, activation='gelu', dropout=0)."""

    def __init__(self, dim: int, heads: int, rngs: nnx.Rngs):
        self.norm1, self.norm2, self.norm3 = (nnx.LayerNorm(dim, epsilon=1e-5, rngs=rngs) for _ in range(3))
        self.self_attn = _MultiHeadAttention(dim, heads, rngs)
        self.cross_attn = _MultiHeadAttention(dim, heads, rngs)
        self.ff1 = _torch_linear(dim, 4 * dim, rngs)
        self.ff2 = _torch_linear(4 * dim, dim, rngs)

    def __call__(self, x, memory):
        h = self.norm1(x)
        x = x + self.self_attn(h, h)
        x = x + self.cross_attn(self.norm2(x), memory)
        return x + self.ff2(jax.nn.gelu(self.ff1(self.norm3(x)), approximate=False))


class WorldStateEncoder(nnx.Module):
    """WorldLens `WorldResidualEncoder` (state_delta, no FiLM): per-frame ordered query states, FP32 output."""

    def __init__(self, cfg: WorldLensConfig, feat_dim: int, rngs: nnx.Rngs):
        h = cfg.qformer_hidden_dim
        self.input_norm = nnx.LayerNorm(feat_dim, epsilon=1e-5, rngs=rngs)
        self.input_proj = _torch_linear(feat_dim, h, rngs)
        self.query_embed = nnx.Param(
            jax.nn.initializers.truncated_normal(0.02)(rngs.params(), (1, cfg.qformer_num_queries, h)))
        # Named attributes, not a list: list indices become integer pytree keys, which openpi's "/"-joined weight
        # merging cannot handle and which Orbax restores as strings ('0'), breaking checkpoint loading.
        self.num_layers = cfg.qformer_num_layers
        for i in range(self.num_layers):
            setattr(self, f"layer_{i}", _DecoderLayer(h, cfg.qformer_num_heads, rngs))
        self.output_norm = nnx.LayerNorm(h, epsilon=1e-5, rngs=rngs)
        self.output_proj = _torch_linear(h, cfg.qformer_query_dim, rngs)

    def __call__(self, feats):  # (N, P, D) -> (N, Q * q_dim) float32
        memory = self.input_proj(self.input_norm(feats))
        x = jnp.broadcast_to(self.query_embed.value, (feats.shape[0], *self.query_embed.value.shape[1:]))
        for layer in (getattr(self, f"layer_{i}") for i in range(self.num_layers)):
            x = layer(x, memory)
        x = self.output_norm(x).astype(jnp.float32)
        w, b = self.output_proj.kernel.value.astype(jnp.float32), self.output_proj.bias.value.astype(jnp.float32)
        states = jnp.einsum("nqh,hd->nqd", x, w, precision=jax.lax.Precision.HIGHEST) + b
        return states.reshape(feats.shape[0], -1)  # ordered query slots, as WorldLens's flatten(1)


class ActionProjector(nnx.Module):
    def __init__(self, cfg: WorldLensConfig, width: int, rngs: nnx.Rngs):
        self.norm = nnx.LayerNorm(width, epsilon=1e-5, rngs=rngs)
        self.fc1 = _torch_linear(width, 128, rngs)
        self.fc2 = _torch_linear(128, cfg.residual_dim, rngs)

    def __call__(self, x):
        return self.fc2(jax.nn.gelu(self.fc1(self.norm(x)), approximate=False))


class WorldLensModules(nnx.Module):
    def __init__(self, cfg: WorldLensConfig, action_width: int, dino_dim: int, rngs: nnx.Rngs):
        self.world_encoder = WorldStateEncoder(cfg, dino_dim, rngs)
        self.action_projector = ActionProjector(cfg, action_width, rngs)


# ---------------------------------------------------------------------------------------------
def raw_logsignature_levels(inc: jax.Array) -> tuple[jax.Array, jax.Array]:
    """(N, T, D) increments -> level 1 (N, D) and antisymmetric level 2 upper triangle (N, D(D-1)/2)."""
    inc = inc.astype(jnp.float32)
    level_one = inc.sum(axis=1)
    prefix = jnp.cumsum(inc, axis=1) - inc
    area = 0.5 * jnp.einsum("nti,ntj->nij", prefix, inc, precision=jax.lax.Precision.HIGHEST)
    area = area - jnp.swapaxes(area, 1, 2)
    iu, ju = np.triu_indices(inc.shape[-1], k=1)
    return level_one, area[:, iu, ju]


def graded_soft_signature(level_one, level_two, scale, rho: float = 1.0):
    """s = (rho^4 + |D|^4 + |A|^2)^(1/4); z = [D/s, A/s^2]. Level 2 is zeroed at L = 1 (WorldLens)."""
    level_two = jnp.where(scale == 1, 0.0, level_two)
    d2 = jnp.square(level_one).sum(-1, keepdims=True)
    a2 = jnp.square(level_two).sum(-1, keepdims=True)
    s2 = jnp.sqrt(rho**4 + jnp.square(d2) + a2)
    return jnp.concatenate([level_one / jnp.sqrt(s2), level_two / s2], axis=-1)


def path_signature(increments, scale, cfg: WorldLensConfig):
    """increments (N, T, R) with T = max_scale; positions >= scale are zeroed (exact padding)."""
    t = increments.shape[1]
    valid = (jnp.arange(t) < scale).astype(jnp.float32)[None, :, None]
    inc = increments.astype(jnp.float32) * valid
    if cfg.time_channel:
        inc = jnp.concatenate([inc, jnp.broadcast_to(valid / scale, (*inc.shape[:2], 1))], axis=-1)
    return graded_soft_signature(*raw_logsignature_levels(inc), scale, cfg.signature_rho)


def worldlens_loss(modules: WorldLensModules, cfg: WorldLensConfig, action_hidden: jax.Array, world_feats: jax.Array, batch: dict):
    """
    action_hidden: (B, H, W) final-normed action-expert outputs.
    world_feats:   (A, 2, T+1, P, D) frozen DINO patch features: [positive, same-episode] paths, T = max_scale.
    batch:         worldlens_row (A,) int, worldlens_start (A,) int, worldlens_scale () int, worldlens_anchor_valid (A,) bool,
                   worldlens_same_valid (A,) bool, worldlens_cross_idx (A, K) int, worldlens_cross_valid (A, K) bool.
    Returns (loss, info). Loss is the mean InfoNCE over anchors that are valid and have >= 1 candidate.
    """
    a, two, frames, p, d = world_feats.shape
    t = frames - 1
    scale = batch["worldlens_scale"]
    states = modules.world_encoder(world_feats.reshape(a * two * frames, p, d)).reshape(a, two, frames, -1)
    world_inc = states[:, :, 1:] - states[:, :, :-1]
    world_sig = path_signature(world_inc.reshape(a * two, t, -1), scale, cfg).reshape(a, two, -1)
    pos_w, same_w = world_sig[:, 0], world_sig[:, 1]

    # Token s+i (target qpos[t+s+i+1]) pairs with world transition frame (t+s+i) -> (t+s+i+1).
    positions = jnp.clip(batch["worldlens_start"][:, None] + jnp.arange(t)[None, :], 0, action_hidden.shape[1] - 1)
    hidden = action_hidden[batch["worldlens_row"][:, None], positions].astype(jnp.float32)
    action_sig = path_signature(modules.action_projector(hidden), scale, cfg)

    def score(x, y):
        return -jnp.square(x - y).sum(-1)

    pos = score(action_sig, pos_w)
    same = score(action_sig, same_w)
    cross = score(action_sig[:, None], pos_w[batch["worldlens_cross_idx"]])
    neg_inf = jnp.float32(-1e30)
    logits = jnp.concatenate([pos[:, None], jnp.where(batch["worldlens_same_valid"], same, neg_inf)[:, None],
                              jnp.where(batch["worldlens_cross_valid"], cross, neg_inf)], axis=1)
    has_neg = batch["worldlens_same_valid"] | batch["worldlens_cross_valid"].any(axis=1)
    scored = batch["worldlens_anchor_valid"] & has_neg
    z = logits / cfg.temperature
    ce = jax.nn.logsumexp(z, axis=1) - z[:, 0]
    n = jnp.maximum(scored.sum(), 1)
    loss = jnp.where(scored, ce, 0.0).sum() / n

    def masked_mean(x, m):
        return jnp.where(m, x, 0.0).sum() / jnp.maximum(m.sum(), 1)

    max_cross = jnp.where(batch["worldlens_cross_valid"], cross, neg_inf).max(axis=1)
    info = {
        "worldlens_loss": loss,
        "worldlens_scored": scored.sum().astype(jnp.float32),
        # cross-episode negatives per scored anchor (V7.12: 4)
        "worldlens_cross_count": masked_mean(batch["worldlens_cross_valid"].sum(axis=1).astype(jnp.float32), scored),
        "worldlens_candidate_acc": masked_mean((logits.argmax(axis=1) == 0).astype(jnp.float32), scored),
        "worldlens_same_acc": masked_mean((pos > same).astype(jnp.float32), scored & batch["worldlens_same_valid"]),
        "worldlens_cross_acc": masked_mean((pos > max_cross).astype(jnp.float32),
                                      scored & batch["worldlens_cross_valid"].any(axis=1)),
        "worldlens_pos_score": masked_mean(pos, scored),
        "worldlens_scale": scale.astype(jnp.float32),
    }
    return loss, info


def worldlens_weight(step, total_steps: int, cfg: WorldLensConfig):
    """WorldLens `compute_worldlens_weight` (constant schedule), `step` = 0-indexed optimizer step about to run."""
    warmup = int(round(total_steps * cfg.warmup_ratio))
    if warmup <= 0:
        return jnp.float32(cfg.lambda_worldlens)
    return cfg.lambda_worldlens * jnp.minimum((step + 1) / warmup, 1.0).astype(jnp.float32)
