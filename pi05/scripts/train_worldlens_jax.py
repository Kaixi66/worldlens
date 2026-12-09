"""JAX pi0.5 (+WorldLens) training on RoboTwin HDF5 data (openpi JAX stack: nnx, FSDP, EMA, Orbax).

    python scripts/train_worldlens_jax.py --config pi05_robotwin50_worldlens --exp-name run1        # pi0.5 + WorldLens
    python scripts/train_worldlens_jax.py --config pi05_robotwin50 --exp-name base1            # pi0.5 baseline

Everything except the data source comes from openpi `scripts/train.py`: `init_train_state` (weight loading,
FSDP sharding), checkpointing, EMA, optimizer. The baseline step *is* openpi's `train_step`. The WorldLens step is
the same code with `Pi0WorldLens.compute_loss_worldlens` as the loss and the WorldLens modules' updates scaled by
`worldlens.lr_scale`. Data: RoboTwin HDF5 read directly (no LeRobot conversion) with openpi's transforms.

Checkpoints: <checkpoint_base_dir>/<config>/<exp_name>/<step>/ (latest full train state, for --resume) and
<...>/<exp_name>/eval/<step>/{params,assets} kept for every save (inference weights only; serve_policy-ready).
"""

from __future__ import annotations

import dataclasses
import functools
import json
import logging
import os
import pathlib
import platform
import shutil
import tempfile
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import flax.nnx as nnx  # noqa: E402
from flax.training import common_utils  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
import torch  # noqa: E402
import tyro  # noqa: E402

from openpi.worldlens import jax_dinov3  # noqa: E402
from openpi.worldlens import jax_worldlens  # noqa: E402
from openpi.worldlens.pi0_worldlens import Pi0WorldLensConfig  # noqa: E402
from openpi.worldlens.robotwin_data_jax import FixedAnchorBatchSampler  # noqa: E402
from openpi.worldlens.robotwin_data_jax import RoboTwinPi05JaxDataset  # noqa: E402
from openpi.worldlens.robotwin_data_jax import make_collate  # noqa: E402
import openpi.models.model as _model  # noqa: E402
import openpi.shared.nnx_utils as nnx_utils  # noqa: E402
import openpi.training.checkpoints as _checkpoints  # noqa: E402
import openpi.training.config as _config  # noqa: E402
import openpi.training.sharding as sharding  # noqa: E402
import openpi.training.utils as training_utils  # noqa: E402
import openpi.transforms as _transforms  # noqa: E402
from scripts import train as official  # noqa: E402


@dataclasses.dataclass
class Args:
    exp_name: str
    config: str = "pi05_robotwin50_worldlens"
    data_dir: str = os.environ.get("ROBOTWIN_DATA", "data/robotwin50")  # processed 50-task RoboTwin HDF5 root
    data_mode: str = "clean"  # clean = RoboTwin leaderboard co-train data (50 clean/task); both = + randomized
    batch_size: int | None = None
    num_train_steps: int | None = None
    save_interval: int | None = None
    log_interval: int | None = None
    fsdp_devices: int | None = None
    num_workers: int = 12
    seed: int | None = None
    resume: bool = False
    overwrite: bool = False
    keep_eval_params: bool = True
    max_steps_this_run: int | None = None  # stop early (smoke tests)
    # WorldLens overrides (pi05_robotwin50_worldlens only)
    lambda_worldlens: float | None = None
    anchors_per_batch: int | None = None  # default: round(batch_size * 0.125) (LiLa V7.12 ratio)
    worldlens_lr_scale: float | None = None


class _LoaderInfo:
    """What openpi's checkpoint code needs from a data loader (norm stats for assets/)."""

    def __init__(self, data_config):
        self._data_config = data_config

    def data_config(self):
        return self._data_config


def _seed_worker(worker_id: int, base: int) -> None:
    import random

    np.random.seed((base + worker_id) % 2**32)
    random.seed(base + worker_id)
    torch.manual_seed(base + worker_id)


def init_train_state_sharded(config, init_rng, mesh, *, resume: bool):
    """openpi `init_train_state`, except the loaded pretrained params go straight to their FSDP shards.

    Upstream passes the whole fp32 checkpoint (12.5 GB for pi0.5) to the init jit with a *replicated* sharding,
    i.e. a full copy on every GPU. That is fine on 80 GB cards, not on shared 48 GB ones. Same result otherwise.
    """
    import flax.traverse_util as traverse_util

    import openpi.training.optimizer as _optimizer

    tx = _optimizer.create_optimizer(config.optimizer, config.lr_schedule, weight_decay_mask=None)

    def init(rng, partial_params=None):
        rng, model_rng = jax.random.split(rng)
        model = config.model.create(model_rng)
        if partial_params is not None:
            graphdef, state = nnx.split(model)
            state.replace_by_pure_dict(partial_params)
            model = nnx.merge(graphdef, state)
        params = nnx.state(model)
        params = nnx_utils.state_map(params, config.freeze_filter, lambda p: p.replace(p.value.astype(jnp.bfloat16)))
        return training_utils.TrainState(
            step=0, params=params, model_def=nnx.graphdef(model), tx=tx,
            opt_state=tx.init(params.filter(config.trainable_filter)),
            ema_decay=config.ema_decay, ema_params=None if config.ema_decay is None else params)

    train_state_shape = jax.eval_shape(init, init_rng)
    state_sharding = sharding.fsdp_sharding(train_state_shape, mesh, log=False)
    if resume:
        return train_state_shape, state_sharding
    partial = official._load_weights_and_validate(config.weight_loader, train_state_shape.params.to_pure_dict())  # noqa: SLF001
    flat_shard = traverse_util.flatten_dict(state_sharding.params.to_pure_dict())
    flat_partial = traverse_util.flatten_dict(partial)
    partial = traverse_util.unflatten_dict({k: jax.device_put(v, flat_shard[k]) for k, v in flat_partial.items()})
    partial_sharding = traverse_util.unflatten_dict({k: flat_shard[k] for k in flat_partial})
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    train_state = jax.jit(init, donate_argnums=(1,), in_shardings=(replicated, partial_sharding),
                          out_shardings=state_sharding)(init_rng, partial)
    return train_state, state_sharding


def worldlens_train_step(config, dino_cfg, rng, state: training_utils.TrainState, batch, dino_params):
    """openpi `train_step` with the WorldLens loss; WorldLens module updates scaled by worldlens.lr_scale."""
    worldlens_cfg = config.model.worldlens
    model = nnx.merge(state.model_def, state.params)
    model.train()
    lam = jax_worldlens.worldlens_weight(state.step, config.num_train_steps, worldlens_cfg)

    def loss_fn(model, rng, observation, actions, worldlens_batch):
        return model.compute_loss_worldlens(rng, observation, actions, worldlens_batch, dino_params, dino_cfg, lam, train=True)

    train_rng = jax.random.fold_in(rng, state.step)
    observation, actions, worldlens_batch = batch
    diff_state = nnx.DiffState(0, config.trainable_filter)
    (loss, aux), grads = nnx.value_and_grad(loss_fn, argnums=diff_state, has_aux=True)(
        model, train_rng, observation, actions, worldlens_batch)

    params = state.params.filter(config.trainable_filter)
    updates, new_opt_state = state.tx.update(grads, state.opt_state, params)
    updates = jax.tree_util.tree_map_with_path(
        lambda path, u: u * worldlens_cfg.lr_scale if jax.tree_util.keystr(path).startswith("['worldlens']") else u, updates)
    new_params = optax.apply_updates(params, updates)
    nnx.update(model, new_params)
    new_params = nnx.state(model)

    new_state = dataclasses.replace(state, step=state.step + 1, params=new_params, opt_state=new_opt_state)
    if state.ema_decay is not None:
        new_state = dataclasses.replace(
            new_state,
            ema_params=jax.tree.map(
                lambda old, new: state.ema_decay * old + (1 - state.ema_decay) * new, state.ema_params, new_params),
        )
    kernel_params = nnx.state(
        model,
        nnx.All(nnx.Param, nnx.Not(nnx_utils.PathRegex(".*/(bias|scale|pos_embedding|input_embedding)")),
                lambda _, x: x.value.ndim > 1),
    )
    worldlens_grads = grads.filter(nnx_utils.PathRegex("worldlens/.*"))
    info = {
        "loss": loss,
        "grad_norm": optax.global_norm(grads),
        "worldlens_grad_norm": optax.global_norm(worldlens_grads),
        "param_norm": optax.global_norm(kernel_params),
        **aux,
    }
    return new_state, info


def export_inference_checkpoint(checkpoint_dir: pathlib.Path, step: int) -> None:
    source = checkpoint_dir / str(step)
    destination = checkpoint_dir / "eval" / str(step)
    if destination.exists() or not (source / "_CHECKPOINT_METADATA").is_file():
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        staging = pathlib.Path(temporary) / "export"
        staging.mkdir()
        for item in ("params", "assets"):
            shutil.copytree(source / item, staging / item, copy_function=os.link)
        staging.rename(destination)
    logging.info(f"kept inference weights: {destination}")


def main(args: Args):
    official.init_logging()
    logging.info(f"Running on: {platform.node()} devices={jax.devices()}")
    if args.config not in ("pi05_robotwin50", "pi05_robotwin50_worldlens"):
        raise ValueError("RoboTwin pi0.5 supports only the baseline and WorldLens Full SFT configs.")
    cfg = _config.get_config(args.config)
    batch_size = cfg.batch_size if args.batch_size is None else args.batch_size
    num_train_steps = cfg.num_train_steps if args.num_train_steps is None else args.num_train_steps
    if (batch_size, num_train_steps) not in ((cfg.batch_size, cfg.num_train_steps), (32, 30_000)):
        raise ValueError(
            f"RoboTwin pi0.5 Full SFT supports batch {cfg.batch_size} with {cfg.num_train_steps:,} steps, "
            "or batch 32 with 30,000 steps for earlier runs."
        )
    rep = {
        "exp_name": args.exp_name,
        "resume": args.resume,
        "overwrite": args.overwrite,
        "batch_size": batch_size,
        "num_train_steps": num_train_steps,
    }
    for k in ("save_interval", "log_interval", "fsdp_devices", "seed"):
        if getattr(args, k) is not None:
            rep[k] = getattr(args, k)
    cfg = dataclasses.replace(cfg, **rep)
    run_args_path = cfg.checkpoint_dir / "run_args.json"
    if args.resume and run_args_path.is_file():
        previous = json.loads(run_args_path.read_text())
        if (previous["batch_size"], previous["num_train_steps"]) != (cfg.batch_size, cfg.num_train_steps):
            raise ValueError("Resume with the batch size and training steps recorded in run_args.json.")
    worldlens_on = isinstance(cfg.model, Pi0WorldLensConfig) and cfg.model.worldlens.enabled
    if worldlens_on:
        lrep = {k: v for k, v in (("lambda_worldlens", args.lambda_worldlens), ("anchors_per_batch", args.anchors_per_batch),
                                  ("lr_scale", args.worldlens_lr_scale)) if v is not None}
        cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, worldlens=dataclasses.replace(cfg.model.worldlens, **lrep)))
    worldlens_cfg = cfg.model.worldlens if worldlens_on else None
    if cfg.batch_size % jax.device_count():
        raise ValueError(f"batch_size {cfg.batch_size} not divisible by {jax.device_count()} devices")
    anchors = worldlens_cfg.resolve_anchors(cfg.batch_size) if worldlens_on else 0
    if worldlens_on and anchors % jax.device_count():
        raise ValueError(f"anchors_per_batch {anchors} not divisible by {jax.device_count()} devices")
    if worldlens_on and anchors < worldlens_cfg.num_cross_episode_negatives + 1:
        # cross-episode negatives come from the other anchors of the batch
        raise ValueError(f"anchors_per_batch {anchors} gives at most {anchors - 1} cross-episode negatives; "
                         f"V7.12 needs {worldlens_cfg.num_cross_episode_negatives} (use >= "
                         f"{worldlens_cfg.num_cross_episode_negatives + 1} anchors)")
    jax.config.update("jax_compilation_cache_dir",
                      os.environ.get("JAX_COMPILATION_CACHE_DIR", str(pathlib.Path("~/.cache/jax").expanduser())))

    rng = jax.random.key(cfg.seed)
    train_rng, init_rng = jax.random.split(rng)
    mesh = sharding.make_mesh(cfg.fsdp_devices)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())

    ckpt_mgr, resuming = _checkpoints.initialize_checkpoint_dir(
        cfg.checkpoint_dir, keep_period=cfg.keep_period, overwrite=cfg.overwrite, resume=cfg.resume)
    inference_steps = {10_000, cfg.num_train_steps - 1} if args.keep_eval_params else set()
    if resuming:
        for step in sorted(inference_steps.intersection(ckpt_mgr.all_steps())):
            export_inference_checkpoint(cfg.checkpoint_dir, step)
    official.init_wandb(cfg, resuming=resuming, enabled=cfg.wandb_enabled)
    start_hint = ckpt_mgr.latest_step() if resuming else 0
    run_args_path.write_text(json.dumps(
        {"args": dataclasses.asdict(args), "worldlens": dataclasses.asdict(worldlens_cfg) if worldlens_cfg else None,
         "batch_size": cfg.batch_size, "num_train_steps": cfg.num_train_steps}, indent=2, default=str))

    # ---- data ---------------------------------------------------------------------------
    data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
    if data_config.norm_stats is None:
        raise FileNotFoundError(f"Norm stats missing for asset_id={data_config.asset_id}; run compute_norm_stats.sh")
    transform = _transforms.compose([
        *data_config.repack_transforms.inputs, *data_config.data_transforms.inputs,
        _transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
        *data_config.model_transforms.inputs])
    image_wh = worldlens_cfg.dino_image_size if worldlens_cfg else (320, 240)
    dataset = RoboTwinPi05JaxDataset(
        args.data_dir, action_horizon=cfg.model.action_horizon, data_mode=args.data_mode,
        worldlens=worldlens_cfg, anchors_ratio=max(anchors, 1) / cfg.batch_size, image_size=image_wh)
    dataset.pi_transform = transform
    seed = cfg.seed + int(start_hint or 0)  # a resumed run draws a fresh sample order
    sampler = FixedAnchorBatchSampler(dataset, cfg.batch_size, anchors, worldlens_cfg.scales if worldlens_cfg else (1,),
                                      seed=seed, worldlens_enabled=worldlens_on)
    loader = torch.utils.data.DataLoader(
        dataset, batch_sampler=sampler, num_workers=args.num_workers,
        collate_fn=make_collate(worldlens_cfg, anchors, (image_wh[1], image_wh[0]), seed),
        multiprocessing_context="spawn" if args.num_workers else None,
        persistent_workers=args.num_workers > 0, prefetch_factor=4 if args.num_workers else None,
        worker_init_fn=functools.partial(_seed_worker, base=seed * 1000))
    logging.info(f"dataset: {len(dataset)} frames, {len(dataset.episode_metadata)} episodes; "
                 f"{len(sampler)} batches/epoch of {cfg.batch_size}; WorldLens anchors/batch={anchors}")

    def to_device(batch):
        pi = jax.tree.map(lambda x: jax.make_array_from_process_local_data(data_sharding, np.asarray(x)), batch["pi"])
        obs = _model.Observation.from_dict(pi)
        if not worldlens_on:
            return obs, pi["actions"]
        lv = {k: (jax.device_put(np.asarray(v), replicated) if np.ndim(v) == 0
                  else jax.make_array_from_process_local_data(data_sharding, np.asarray(v)))
              for k, v in batch["worldlens"].items()}
        return obs, pi["actions"], lv

    def epochs():
        while True:
            yield from loader

    batches = epochs()
    batch = to_device(next(batches))
    logging.info(f"first batch:\n{training_utils.array_tree_to_info(batch)}")

    # ---- model / state ------------------------------------------------------------------
    train_state, state_sharding = init_train_state_sharded(cfg, init_rng, mesh, resume=resuming)
    jax.block_until_ready(train_state)
    if resuming:
        train_state = _checkpoints.restore_state(ckpt_mgr, train_state, _LoaderInfo(data_config))
    if worldlens_on:
        dino_params, dino_cfg = jax_dinov3.load(worldlens_cfg.dino_path, dtype=jnp.bfloat16)
        dino_params = jax.device_put(dino_params, replicated)
        worldlens_shard = {k: replicated if k == "worldlens_scale" else data_sharding for k in batch[2]}
        step_fn = jax.jit(
            functools.partial(worldlens_train_step, cfg, dino_cfg),
            in_shardings=(replicated, state_sharding, (data_sharding, data_sharding, worldlens_shard), replicated),
            out_shardings=(state_sharding, replicated), donate_argnums=(1,))

        def run_step(state, b):
            return step_fn(train_rng, state, b, dino_params)
    else:
        step_fn = jax.jit(
            functools.partial(official.train_step, cfg),
            in_shardings=(replicated, state_sharding, data_sharding),
            out_shardings=(state_sharding, replicated), donate_argnums=(1,))

        def run_step(state, b):
            return step_fn(train_rng, state, b)

    start_step = int(train_state.step)
    stop = cfg.num_train_steps if args.max_steps_this_run is None else min(cfg.num_train_steps, start_step + args.max_steps_this_run)
    log_path = cfg.checkpoint_dir / "train_log.jsonl"
    infos, t0 = [], time.time()
    for step in range(start_step, stop):
        with sharding.set_mesh(mesh):
            train_state, info = run_step(train_state, batch)
        infos.append(info)
        if step % cfg.log_interval == 0 or step == stop - 1:
            reduced = jax.device_get(jax.tree.map(jnp.mean, common_utils.stack_forest(infos)))
            dt = (time.time() - t0) / len(infos)
            logging.info(f"Step {step}: " + ", ".join(f"{k}={v:.4f}" for k, v in reduced.items()) + f", sec/step={dt:.2f}")
            with log_path.open("a") as f:
                f.write(json.dumps({"step": step, "sec_per_step": dt, **{k: float(v) for k, v in reduced.items()}}) + "\n")
            infos, t0 = [], time.time()
        batch = to_device(next(batches))
        should_export = step in inference_steps
        if (step % cfg.save_interval == 0 and step > start_step) or should_export or step == cfg.num_train_steps - 1:
            _checkpoints.save_state(ckpt_mgr, train_state, _LoaderInfo(data_config), step)
            if should_export:
                ckpt_mgr.wait_until_finished()
                export_inference_checkpoint(cfg.checkpoint_dir, step)

    logging.info("Waiting for checkpoint manager to finish")
    ckpt_mgr.wait_until_finished()


if __name__ == "__main__":
    main(tyro.cli(Args))
