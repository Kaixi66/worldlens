"""Frozen DINOv3 ViT in pure JAX (inference only), loading the HF checkpoint directory.

Same math as HF `DINOv3ViTModel` in eval mode (no RoPE augmentation) and as `openpi.worldlens.dinov3`
(PyTorch, bit-exact with HF in fp32). Parameters are a plain dict of arrays kept *outside* the
TrainState: never trained, never EMA'd, never checkpointed.

`patch_features(params, cfg, pixels, layer=-4)` returns hidden_states[layer] patch tokens with HF
semantics (hidden_states[i] = output of block i; hidden_states[-1] = final-normed output).
"""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib

import jax
import jax.numpy as jnp
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


@dataclasses.dataclass(frozen=True)
class DinoConfig:
    hidden_size: int
    num_heads: int
    num_layers: int
    patch_size: int
    num_register_tokens: int
    rope_theta: float
    layer_norm_eps: float

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads


def load(path: str | pathlib.Path, dtype=jnp.bfloat16) -> tuple[dict, DinoConfig]:
    """Load HF DINOv3 weights into a stacked-layer param dict (layer params have a leading [L] axis)."""
    import safetensors.numpy

    path = pathlib.Path(path)
    hf = json.loads((path / "config.json").read_text())
    if hf.get("model_type") != "dinov3_vit":
        raise ValueError(f"Expected a dinov3_vit checkpoint at {path}")
    if hf.get("use_gated_mlp", False) or hf.get("hidden_act", "gelu") != "gelu":
        raise NotImplementedError("Only the GELU-MLP DINOv3 variants (ViT-S/B/L) are supported")
    cfg = DinoConfig(
        hidden_size=hf["hidden_size"],
        num_heads=hf["num_attention_heads"],
        num_layers=hf["num_hidden_layers"],
        patch_size=hf["patch_size"],
        num_register_tokens=hf.get("num_register_tokens", 0),
        rope_theta=hf.get("rope_theta", 100.0),
        layer_norm_eps=hf.get("layer_norm_eps", 1e-5),
    )
    w = {}
    for f in sorted(path.glob("*.safetensors")):
        w.update(safetensors.numpy.load_file(str(f)))
    for prefix in ("dinov3_vit.", "model."):
        if all(k.startswith(prefix) for k in w):
            w = {k[len(prefix):]: v for k, v in w.items()}
    d = cfg.hidden_size

    def stack(name):
        return np.stack([w[f"layer.{i}.{name}"] for i in range(cfg.num_layers)])

    k_bias = (np.stack([w[f"layer.{i}.attention.k_proj.bias"] for i in range(cfg.num_layers)])
              if "layer.0.attention.k_proj.bias" in w else np.zeros((cfg.num_layers, d), np.float32))
    params = {
        "patch_w": w["embeddings.patch_embeddings.weight"].reshape(d, -1).T,  # (3*p*p, D), (c, kh, kw) order
        "patch_b": w["embeddings.patch_embeddings.bias"],
        "cls": w["embeddings.cls_token"].reshape(1, d),
        "reg": w["embeddings.register_tokens"].reshape(-1, d),
        "norm_scale": w["norm.weight"],
        "norm_bias": w["norm.bias"],
        "layers": {
            "ln1_scale": stack("norm1.weight"), "ln1_bias": stack("norm1.bias"),
            "q_w": np.swapaxes(stack("attention.q_proj.weight"), 1, 2), "q_b": stack("attention.q_proj.bias"),
            "k_w": np.swapaxes(stack("attention.k_proj.weight"), 1, 2), "k_b": k_bias,
            "v_w": np.swapaxes(stack("attention.v_proj.weight"), 1, 2), "v_b": stack("attention.v_proj.bias"),
            "o_w": np.swapaxes(stack("attention.o_proj.weight"), 1, 2), "o_b": stack("attention.o_proj.bias"),
            "ls1": stack("layer_scale1.lambda1"),
            "ln2_scale": stack("norm2.weight"), "ln2_bias": stack("norm2.bias"),
            "up_w": np.swapaxes(stack("mlp.up_proj.weight"), 1, 2), "up_b": stack("mlp.up_proj.bias"),
            "down_w": np.swapaxes(stack("mlp.down_proj.weight"), 1, 2), "down_b": stack("mlp.down_proj.bias"),
            "ls2": stack("layer_scale2.lambda1"),
        },
    }
    params = jax.tree.map(lambda x: jnp.asarray(x, dtype=dtype), params)
    return params, cfg


def _layer_norm(x, scale, bias, eps):
    x32 = x.astype(jnp.float32)
    mean = x32.mean(-1, keepdims=True)
    var = jnp.square(x32 - mean).mean(-1, keepdims=True)
    return ((x32 - mean) * jax.lax.rsqrt(var + eps) * scale.astype(jnp.float32) + bias.astype(jnp.float32)).astype(x.dtype)


def _rope(cfg: DinoConfig, h: int, w: int):
    inv_freq = 1.0 / cfg.rope_theta ** np.arange(0, 1, 4 / cfg.head_dim, dtype=np.float32)
    ch = np.arange(0.5, h, dtype=np.float32) / h
    cw = np.arange(0.5, w, dtype=np.float32) / w
    coords = np.stack(np.meshgrid(ch, cw, indexing="ij"), axis=-1).reshape(-1, 2) * 2.0 - 1.0
    angles = 2 * math.pi * coords[:, :, None] * inv_freq[None, None, :]
    angles = np.tile(angles.reshape(angles.shape[0], -1), (1, 2))
    return jnp.asarray(np.cos(angles)), jnp.asarray(np.sin(angles))


def _rotate_half(x):
    x1, x2 = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([-x2, x1], axis=-1)


def normalize_uint8(images_hwc: jax.Array) -> jax.Array:
    """uint8 [..., H, W, 3] RGB -> ImageNet-normalized float32 [..., 3, H, W] (WorldLens `_normalize_image`)."""
    x = images_hwc.astype(jnp.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return jnp.moveaxis(x, -1, -3)


def patch_features(params: dict, cfg: DinoConfig, pixels: jax.Array, layer: int = -4) -> jax.Array:
    """pixels: [N, 3, H, W] ImageNet-normalized. Returns [N, patches, D] in params dtype."""
    dtype = params["patch_w"].dtype
    n, c, height, width = pixels.shape
    p = cfg.patch_size
    gh, gw = height // p, width // p
    x = pixels.astype(dtype).reshape(n, c, gh, p, gw, p).transpose(0, 2, 4, 1, 3, 5).reshape(n, gh * gw, c * p * p)
    x = x @ params["patch_w"] + params["patch_b"]
    prefix = 1 + cfg.num_register_tokens
    x = jnp.concatenate([jnp.broadcast_to(params["cls"], (n, 1, cfg.hidden_size)),
                         jnp.broadcast_to(params["reg"], (n, cfg.num_register_tokens, cfg.hidden_size)), x], axis=1)
    cos, sin = (a.astype(dtype) for a in _rope(cfg, gh, gw))
    num_states = cfg.num_layers + 1
    index = layer % num_states
    eps = cfg.layer_norm_eps

    def block(x, lp):
        h = _layer_norm(x, lp["ln1_scale"], lp["ln1_bias"], eps)

        def heads(t):
            return t.reshape(n, -1, cfg.num_heads, cfg.head_dim)

        q = heads(h @ lp["q_w"] + lp["q_b"])
        k = heads(h @ lp["k_w"] + lp["k_b"])
        v = heads(h @ lp["v_w"] + lp["v_b"])
        qp, kp = q[:, prefix:], k[:, prefix:]
        cs, sn = cos[None, :, None, :], sin[None, :, None, :]
        q = jnp.concatenate([q[:, :prefix], qp * cs + _rotate_half(qp) * sn], axis=1)
        k = jnp.concatenate([k[:, :prefix], kp * cs + _rotate_half(kp) * sn], axis=1)
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k, preferred_element_type=jnp.float32) / math.sqrt(cfg.head_dim)
        attn = jax.nn.softmax(logits, axis=-1).astype(dtype)
        o = jnp.einsum("bhqk,bkhd->bqhd", attn, v).reshape(n, -1, cfg.hidden_size)
        x = x + (o @ lp["o_w"] + lp["o_b"]) * lp["ls1"]
        h = _layer_norm(x, lp["ln2_scale"], lp["ln2_bias"], eps)
        h = jax.nn.gelu(h @ lp["up_w"] + lp["up_b"], approximate=False) @ lp["down_w"] + lp["down_b"]
        return x + h * lp["ls2"], None

    layers = jax.tree.map(lambda a: a[:index], params["layers"])  # hidden_states[index] = output of block `index`
    x, _ = jax.lax.scan(jax.checkpoint(block), x, layers)
    if index == num_states - 1:
        x = _layer_norm(x, params["norm_scale"], params["norm_bias"], eps)
    return x[:, prefix:]
