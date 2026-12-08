# WorldLens

WorldLens is a training-only auxiliary loss for vision-language-action (VLA) policies. It aligns the policy's action
representation (the action-expert hidden states) with **multi-scale world evolution**: frozen DINOv3 features are
compressed by a Q-Former into a latent state trajectory, both paths are encoded with log-signatures, and the two
are contrasted with InfoNCE. WorldLens is not used at inference time and adds no inference cost.
(The project was previously called **LAVA**.)

This repository implements the same WorldLens objective (default version **V7.12**) on two backbones. Both are
trained jointly on **all 50 tasks of RoboTwin 2.0** (one model for all tasks) and evaluated on all 50 tasks:

| | `lila/` | `pi05/` |
|---|---|---|
| Backbone | LiLa-WAM (PyTorch) | pi0.5 (Physical Intelligence openpi, **JAX**) |
| Training data | **clean + randomized**: 50 demo_clean + 200 demo_randomized episodes per task | **clean only**: 50 demo_clean episodes per task (the RoboTwin leaderboard training data); no randomized data |
| Recipe | Same as our earlier 10-task experiments: Stage 1, 12 epochs, batch 128, lr 2e-4 → 5e-5 | Adapted from RoboTwin `pi05_aloha_full_base`: full fine-tuning, global batch 32, 30k steps |
| Baseline | Same config with WorldLens disabled | Same config without the WorldLens loss |
| WorldLens | V7.12: λ = 0.01, ~1/8 of the samples are anchors, 1 same-episode + 4 cross-episode negatives | Same candidates; 8 anchors per batch of 32 (so every anchor has 4 cross-episode negatives) |

Result so far (10 tasks): LiLa-WAM baseline 68.6% → **+ WorldLens V7.12 73.2%** (see [docs/](docs/)).

There are only training and evaluation scripts, organized as `scripts/robotwin/<backbone>/{train,eval}/`;
`MODE=worldlens|baseline` selects WorldLens or the baseline. Environment, weights and data are prepared with the
copy-paste commands below.

---

## Contents

- [0. Repository layout](#0-repository-layout)
- [1. Environment](#1-environment)
- [2. Pretrained weights](#2-pretrained-weights)
- [3. Data](#3-data)
- [4. Training](#4-training)
- [5. Evaluation](#5-evaluation)
- [6. Configuration](#6-configuration)
- [7. Troubleshooting](#7-troubleshooting)
- [8. Documentation](#8-documentation)

---

## 0. Repository layout

```
WorldLens/
├── README.md
├── scripts/robotwin/
│   ├── lila/{train,eval}/       LiLa training / RoboTwin simulation evaluation
│   └── pi05/{train,eval}/       pi0.5 training / simulation evaluation (same protocol as LiLa)
├── docs/                        experiment summary, findings, roadmap, pi0.5 port notes (in Chinese)
├── lila/                        LiLa-WAM + WorldLens (PyTorch)
│   ├── train.py                 training entry point
│   ├── models/vla_model_fm.py   model; the WorldLens implementation lives here
│   ├── dataloader/dataset.py    RoboTwin dataset, WorldLens anchor / negative sampling (reused by pi0.5)
│   ├── configs/
│   │   ├── robotwin50_worldlens_v712.yaml   ★ 50-task WorldLens V7.12 (default)
│   │   ├── robotwin50_baseline.yaml         ★ 50-task LiLa-WAM baseline (differs only by the WorldLens switch)
│   │   └── robotwin_worldlens_v*.yaml       earlier versions (10 tasks, V6.1 – V7.20)
│   ├── eval_vla_bridge.py       RoboTwin evaluation loop (shared by both backbones)
│   ├── utils/                   data cleaning, LiLa training view, task condition, eval summary
│   └── tests/                   unit tests
└── pi05/                        openpi + WorldLens (JAX)
    ├── src/openpi/worldlens/    WorldLens in JAX, pi0.5 model, data loading
    ├── src/openpi/training/config.py   Full SFT configs pi05_robotwin50 / pi05_robotwin50_worldlens
    ├── scripts/train_worldlens_jax.py  training entry point
    ├── robotwin_client/         pi0.5 client for the evaluation bridge
    └── assets/robotwin/robotwin50_clean/norm_stats.json   pi0.5 normalization stats (precomputed)
```

---

## 1. Environment

Requirements: Linux, NVIDIA GPUs (CUDA 12.x driver), `python3.10`, `git`, `unzip`, and
[`uv`](https://docs.astral.sh/uv/) (`pip install --user uv`).

### 1.1 Paths

The scripts read a few environment variables; by default everything lives inside the repository. To put large
files elsewhere, add to `~/.bashrc`:

```bash
export WORLDLENS_DATA=/path/to/big_disk/worldlens/data         # datasets
export WORLDLENS_CKPT=/path/to/big_disk/worldlens/checkpoints  # pretrained weights
export WORLDLENS_RUNS=/path/to/big_disk/worldlens/runs         # training outputs and evaluation results
export ROBOTWIN_ROOT=/path/to/RoboTwin                          # RoboTwin code (default <repo>/third_party/RoboTwin)
```

All commands below are run from the repository root and assume these variables are set (or fall back to defaults):

```bash
cd WorldLens
export WORLDLENS_DATA=${WORLDLENS_DATA:-$PWD/data} WORLDLENS_CKPT=${WORLDLENS_CKPT:-$PWD/checkpoints}
export ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-$PWD/third_party/RoboTwin}
```

### 1.2 RoboTwin 2.0 (needed for simulation evaluation)

```bash
git clone --branch stable_2.0 https://github.com/RoboTwin-Platform/RoboTwin.git $ROBOTWIN_ROOT
cd $ROBOTWIN_ROOT/assets
for name in background_texture embodiments objects; do            # simulation assets, ~10 GB
  huggingface-cli download TianxingChen/RoboTwin2.0 $name.zip --repo-type dataset --local-dir . && unzip -q $name.zip && rm $name.zip
done
cd $ROBOTWIN_ROOT && python3 script/update_embodiment_config_path.py && cd -
```

The `stable_2.0` branch is required (the evaluation bridge relies on its `task_config/` layout).

### 1.3 LiLa environment (LiLa training + simulation for both backbones)

```bash
python3.10 -m venv lila/.venv
PY=$PWD/lila/.venv/bin/python
$PY -m pip install -U pip "setuptools<70" wheel
$PY -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
$PY -m pip install "transformers==5.0.0rc0" omegaconf accelerate h5py pytest opencv-python-headless \
  "numpy<2" tqdm matplotlib pillow safetensors huggingface_hub scipy

# ---- simulation dependencies (skip if you only train) ----
$PY -m pip install transforms3d==0.4.2 sapien==3.0.0b1 scipy==1.10.1 mplib==0.2.1 gymnasium==0.29.1 \
  trimesh==4.4.3 open3d==0.18.0 imageio imageio-ffmpeg pydantic zarr "pyglet<2" moviepy termcolor av pyyaml
# the two source patches from RoboTwin's script/_install.sh
SAPIEN_DIR=$($PY -c 'import sapien, os; print(os.path.dirname(sapien.__file__))')
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $SAPIEN_DIR/wrapper/urdf_loader.py
MPLIB_DIR=$($PY -c 'import mplib, os; print(os.path.dirname(mplib.__file__))')
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $MPLIB_DIR/planner.py
git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git $ROBOTWIN_ROOT/envs/curobo
(cd $ROBOTWIN_ROOT/envs/curobo && $PY -m pip install -e . --no-build-isolation)
$PY -m pip install warp-lang==1.12.0
$PY -m pip install -e pi05/packages/openpi-client                # client used by the pi0.5 evaluation
```

Replace `cu128` with your CUDA version if needed (e.g. `cu126`).

Check: `cd lila && .venv/bin/python -m pytest -q tests && cd ..` should report `239 passed, 2 skipped`
(the two skipped tests need the git history of the original LAVA repository).

### 1.4 pi0.5 environment (openpi, JAX)

```bash
cd pi05 && GIT_LFS_SKIP_SMUDGE=1 uv sync && uv pip install h5py && cd ..
pi05/.venv/bin/python -c "import jax, openpi.worldlens.pi0_worldlens; print(jax.devices())"   # should list the GPUs
```

This installs into `pi05/.venv` (Python 3.11, JAX 0.5.3 + CUDA 12). The WorldLens code is installed together with openpi.

---

## 2. Pretrained weights

**DINOv3 ViT-L/16** (the frozen world encoder of WorldLens, also LiLa's vision encoder) is gated on Hugging Face.
Request access at <https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m>, then:

```bash
huggingface-cli login
huggingface-cli download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir $WORLDLENS_CKPT/dinov3-vitl16-pretrain-lvd1689m
```

If Hugging Face is not reachable, use ModelScope (no access request needed):

```bash
pip install --user modelscope
python3 -c "from modelscope import snapshot_download as d; d('facebook/dinov3-vitl16-pretrain-lvd1689m', local_dir='$WORLDLENS_CKPT/dinov3-vitl16-pretrain-lvd1689m')"
```

**pi05_base** (pi0.5 initialization; pi0.5 only) is downloaded automatically by openpi from `gs://openpi-assets`
when training starts. **If compute nodes have no internet access**, download it on a login node and point training
to the local copy:

```bash
OPENPI_DATA_HOME=$WORLDLENS_CKPT/openpi pi05/.venv/bin/python -c "
from openpi.shared import download
download.maybe_download('gs://openpi-assets/checkpoints/pi05_base/params')
download.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token': 'anon'})"
export PI05_BASE_PARAMS=$WORLDLENS_CKPT/openpi/openpi-assets/checkpoints/pi05_base/params
```

---

## 3. Data

The data comes from the Hugging Face dataset
[`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0) (robot: aloha-agilex).
Each task has two zips: `aloha-agilex_clean_50.zip` (50 clean episodes) and `aloha-agilex_randomized_500.zip`
(500 domain-randomized episodes).

### 3.1 pi0.5: processed clean-50 set (download only)

pi0.5 trains on the 50 `demo_clean` episodes of each task. The processed set is on Hugging Face:
[`AAyano/RoboTwin2.0-aloha-agilex-clean50-processed`](https://huggingface.co/datasets/AAyano/RoboTwin2.0-aloha-agilex-clean50-processed)
(~29 GB, same `<task>/demo_clean/{data,instructions}` layout and HDF5 fields as the original zips).

```bash
hf download AAyano/RoboTwin2.0-aloha-agilex-clean50-processed --repo-type dataset \
  --local-dir $WORLDLENS_DATA/robotwin50_clean
find $WORLDLENS_DATA/robotwin50_clean -path "*demo_clean/data/*.hdf5" | wc -l   # 2438
```

It was built from `TianxingChen/RoboTwin2.0@3dc3b79` (`dataset/*/aloha-agilex_clean_50.zip`, 2500 episodes):

1. extract `data/` and `instructions/`;
2. drop the 62 episodes in which an arm joint of `joint_action/vector` (all dims except grippers 6, 13) leaves
   [-π, π], found with [`pi05/scripts/find_outliers_robotwin.py`](pi05/scripts/find_outliers_robotwin.py) on this
   data (list: `removed_outliers.tsv` in the dataset);
3. remove stationary segments with `lila/utils/clean_dataset_stationary.py` (threshold 1e-6, margin 1),
   452,914 frames remain.

`scripts/robotwin/pi05/train/train.sh` reads `$WORLDLENS_DATA/robotwin50_clean` (override with `PI05_DATA_DIR`).

### 3.2 LiLa: download, extract, clean (clean + randomized)

```bash
RAW=$WORLDLENS_DATA/robotwin_raw; DATA=$WORLDLENS_DATA/robotwin50

# (1) download the zips of all 50 tasks (for pi0.5 only, drop the randomized pattern)
huggingface-cli download TianxingChen/RoboTwin2.0 --repo-type dataset --local-dir $RAW \
  --include "dataset/*/aloha-agilex_clean_50.zip" "dataset/*/aloha-agilex_randomized_500.zip"

# (2) extract only data/ and instructions/ into <task>/demo_{clean,randomized}/{data,instructions}
for zip in $RAW/dataset/*/aloha-agilex_*.zip; do
  task=$(basename $(dirname $zip)); name=$(basename $zip .zip)
  split=$([[ $name == *clean* ]] && echo demo_clean || echo demo_randomized)
  [[ -d $DATA/$task/$split/data ]] && continue
  unzip -q -o $zip "$name/data/*" "$name/instructions/*" -d $DATA/$task/.tmp
  mkdir -p $DATA/$task/$split && mv $DATA/$task/.tmp/$name/{data,instructions} $DATA/$task/$split/ && rm -rf $DATA/$task/.tmp
done

# (3) remove outliers (429 episodes with joint angles beyond ±π, same as in all previous experiments).
#     Note: this list was produced on an earlier local copy of the data. On the current HF release it does not
#     match for demo_clean (only 6 of its 34 clean entries exceed ±π; 56 other clean episodes do), which is why
#     pi0.5 uses the recomputed set of 3.1. It is kept here so LiLa stays comparable with earlier runs.
grep -oE "/data/[a-z0-9_]+/demo_(clean|randomized)/data/episode[0-9]+\.hdf5" "lila/utils/outlier_files 500-all.txt" \
  | sed 's#^/data/##' | sort -u | while read -r rel; do
    rm -f "$DATA/$rel" "$DATA/${rel%/data/*}/instructions/$(basename $rel .hdf5).json"; done

# (4) remove stationary segments (LiLa-WAM tool; modifies the HDF5 files in place)
(cd lila && .venv/bin/python utils/clean_dataset_stationary.py --dataset_dir $DATA --data_mode both --report_dir $DATA/.cleaning_report)

# (5) check: there should be 2466 clean episodes (50×50 minus 34 outliers)
find $DATA -path "*demo_clean/data/*.hdf5" | wc -l
```

The zips can be deleted afterwards (`rm -rf $RAW`).

Episode format (`<task>/demo_{clean,randomized}/data/episode<N>.hdf5`):

| Field | Content |
|---|---|
| `joint_action/vector` | (T, 14) joint angles: left arm 6 + left gripper 1 + right arm 6 + right gripper 1 |
| `endpose/*` | end-effector poses and grippers (LiLa's state) |
| `observation/{head,left,right}_camera/rgb` | one JPEG byte string per frame |
| `<task>/demo_*/instructions/episode<N>.json` | language instructions (seen / unseen); pi0.5 uses them as prompts |

### 3.3 LiLa training view (LiLa only)

```bash
PY=lila/.venv/bin/python
# (1) symlink view with 50 clean + exactly 200 randomized episodes per task (no copies) + LiLa normalization stats
$PY lila/utils/build_robotwin_subset.py --source $WORLDLENS_DATA/robotwin50 \
  --output $WORLDLENS_DATA/robotwin50_mix200 --assets-dir $WORLDLENS_DATA/robotwin50_mix200_assets \
  --clean-per-task 50 --randomized-per-task 200
# (2) per-task condition vectors (DINOv3 CLS of last frame − first frame, averaged per task); 1 GPU, ~10–20 min
(cd lila && CUDA_VISIBLE_DEVICES=0 .venv/bin/python utils/precompute_task_cond.py \
  --config configs/robotwin50_worldlens_v712.yaml --dataset_dir $WORLDLENS_DATA/robotwin50_mix200 \
  --output_dir $WORLDLENS_DATA/robotwin50_mix200_assets/taskcond \
  --checkpoint_path $WORLDLENS_CKPT/dinov3-vitl16-pretrain-lvd1689m)
```

Randomized episodes are taken in episode-index order, skipping episodes with out-of-range joint actions. This is
exactly the selection rule of the earlier 10-task experiments.

### 3.4 pi0.5 normalization stats (usually not needed)

The repository ships `pi05/assets/robotwin/robotwin50_clean/norm_stats.json`, computed from the 2438 episodes of
the processed set in 3.1. Recompute only if you change the data:

```bash
(cd pi05 && JAX_PLATFORMS=cpu .venv/bin/python scripts/compute_norm_stats_robotwin.py --config pi05_robotwin50 \
  --data-dir $WORLDLENS_DATA/robotwin50_clean --task-set 50 --data-mode clean)
```

### 3.5 Resulting layout

```
$WORLDLENS_DATA/
├── robotwin50_clean/                3.1 pi0.5 data (processed clean-50)
│   └── <task>/demo_clean/{data,instructions}/
├── robotwin50/                      3.2 LiLa data
│   └── <task>/demo_{clean,randomized}/{data,instructions}/
├── robotwin50_mix200/               3.3 symlink view (LiLa)
└── robotwin50_mix200_assets/
    ├── stat-robotwin50-mix200.json  LiLa normalization stats
    └── taskcond/<task>/task_cond.npy
$WORLDLENS_CKPT/
├── dinov3-vitl16-pretrain-lvd1689m/
└── openpi/...                       (optional) local copy of pi05_base
```

---

## 4. Training

```bash
# LiLa (single GPU)
MODE=baseline  GPUS=0 BACKGROUND=true bash scripts/robotwin/lila/train/train.sh
MODE=worldlens GPUS=1 BACKGROUND=true bash scripts/robotwin/lila/train/train.sh

# pi0.5 (single process, multiple GPUs)
MODE=baseline  GPUS=0,1 BACKGROUND=true bash scripts/robotwin/pi05/train/train.sh
MODE=worldlens GPUS=2,3 BACKGROUND=true bash scripts/robotwin/pi05/train/train.sh
```

`BACKGROUND=true` runs the job with nohup and prints the PID and log path. `--dry-run` only prints the command,
which is a quick way to check paths.

### 4.1 LiLa

- The original runs used one H100 NVL, batch 128, ~18 GB peak memory.
- Output: `$WORLDLENS_RUNS/lila/stage1/<RUN_NAME>/`, with RUN_NAME `robotwin50_baseline` / `robotwin50_worldlens_v712`:
  - `sft_*/log/train_loss_*.csv`: one row per step (metrics are explained in
    [docs/v7_series_summary, section 7](docs/v7_series_summary_2026-10-03.md));
  - `checkpoint_<RUN_NAME>_epoch_<n>.pt`: every 2 epochs;
  - `train_stage1_<time>.log`: run log; the `.commit` file next to it records the git commit.
- **Resuming**: run the same command again; training continues from the latest checkpoint (useful on preemptible clusters).
- Versions are always compared at the **final Stage 1 epoch (12)**.
- **Duration**: 10 tasks (~2,500 episodes) take ~12.5 h on an H100 NVL; 50 tasks have ~12,500 episodes, so
  12 epochs take an estimated 2.5–3 days on one H100.

Common variants:

```bash
MODE=worldlens bash scripts/robotwin/lila/train/train.sh training.lambda_worldlens=0.017     # any OmegaConf override
MODE=worldlens BATCH_SIZE=64 GRAD_ACCUM_STEPS=2 bash scripts/robotwin/lila/train/train.sh     # less memory (anchors per step drop to 8)
MODE=worldlens STAGE=stage2 bash scripts/robotwin/lila/train/train.sh                         # Stage 2: init from epoch 12, 4 epochs, lr 4e-5
MODE=worldlens VERSION=v720 bash scripts/robotwin/lila/train/train.sh                         # other version (create configs/robotwin50_worldlens_v720.yaml first)
```

### 4.2 pi0.5

- All GPUs in `GPUS` are used (default `0,1`); global batch 32 must be divisible by the device count. WorldLens
  uses 8 anchors per batch by default, which must also be divisible by the device count (1, 2, 4 or 8 GPUs).
  Cross-episode negatives are the other anchors' world paths, so V7.12's 4 cross-episode negatives need at least
  5 anchors; at batch 32 the LiLa ratio of 1/8 would give only 4 anchors (3 negatives), hence the floor of 8.
  `train_log.jsonl` reports `worldlens_cross_count` (should be 4.0).
- **Memory**: start with two A100/H100 80 GB GPUs and `FSDP_DEVICES=2` (the launcher default for multiple GPUs).
  For four 40/48 GB GPUs, try `FSDP_DEVICES=4`. With a single GPU the launcher defaults to `FSDP_DEVICES=1`;
  fit and speed are not guaranteed. FSDP must divide the visible GPU count. Eight-GPU WorldLens runs require
  an explicit compatible anchor count (e.g. 8), which changes the anchor ratio and is not the default recipe.
  Run a smoke test before committing to a long rental.
- **On a new cluster, run a smoke test first** (20 steps, nothing saved; shows loss, memory and speed within
  minutes; the first step compiles for a few minutes):
  ```bash
  MODE=worldlens GPUS=0,1 SMOKE=true bash scripts/robotwin/pi05/train/train.sh
  ```
- Output: `$WORLDLENS_RUNS/pi05/<config>/<EXP_NAME>/`, with default full-FT EXP_NAME `baseline_v1_bs32_30k` / `worldlens_v1_bs32_30k`:
  - `train_log.jsonl`: one row every 100 steps (loss, grad_norm, sec_per_step; WorldLens runs also log
    worldlens_loss, worldlens_candidate_acc, …). Follow it with
    `tail -f $WORLDLENS_RUNS/pi05/pi05_robotwin50_worldlens/worldlens_v1_bs32_30k/train_log.jsonl`;
  - `<step>/`: latest full training state for resuming (only the latest is kept);
  - `eval/<step>/`: inference weights of every save (10k, 20k and the last step), used by evaluation;
  - run logs: `$WORLDLENS_RUNS/pi05/logs/`.
- **Resuming**: add `RESUME=true` for a run with the same recipe and experiment name. Older training recipes
  are no longer supported by this launcher; do not resume their checkpoints into the fixed Full SFT recipe.
- WorldLens hyperparameters: append e.g. `--lambda-worldlens 0.005`, `--anchors-per-batch 16`, `--worldlens-lr-scale 1`.
- Both modes use the same fixed Full SFT recipe: global batch 32, 30k steps. The training entry point rejects other batch sizes or step counts.

### 4.3 Slurm

```bash
sbatch --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=3-00:00:00 --requeue -o %x-%j.out \
  --wrap "MODE=worldlens GPUS=0 bash scripts/robotwin/lila/train/train.sh"
sbatch --gres=gpu:4 --cpus-per-task=32 --mem=256G --time=3-00:00:00 -o %x-%j.out \
  --wrap "MODE=worldlens GPUS=0,1,2,3 FSDP_DEVICES=4 bash scripts/robotwin/pi05/train/train.sh"
```

Add the `--account/--partition/--qos` your cluster requires. LiLa resumes automatically after preemption and
requeue; for pi0.5, resubmit with `RESUME=true`. Keep the `WORLDLENS_*` directories and the `-o` log on a shared
file system visible to compute nodes. If they point to a login node's `/tmp`, the job fails after ~1 s with no log.

---

## 5. Evaluation

Protocol (identical for both backbones; also the RoboTwin leaderboard protocol): 50 tasks, `demo_clean`, unseen
instructions, **100 episodes per task**, seed 0.

```bash
MODE=baseline  GPUS=0,1,2,3 BACKGROUND=true bash scripts/robotwin/lila/eval/eval.sh   # default: Stage 1 epoch 12
MODE=worldlens GPUS=4,5,6,7 BACKGROUND=true bash scripts/robotwin/lila/eval/eval.sh
MODE=baseline  GPUS=0,1,2,3 BACKGROUND=true bash scripts/robotwin/pi05/eval/eval.sh   # default: latest eval/<step>
MODE=worldlens GPUS=4,5,6,7 BACKGROUND=true bash scripts/robotwin/pi05/eval/eval.sh
```

- Each ID in `GPUS` starts one simulation worker; tasks are assigned round-robin. For pi0.5, each GPU also runs a
  policy server. A GPU can be listed several times (e.g. `0,0,1,1`) to run 2 workers per GPU.
- Results: `<OUT_DIR>/summary.txt` (per-task success rates and the average). OUT_DIR is printed at start; the
  default is under `$WORLDLENS_RUNS/eval/{lila,pi05}/...`.
- Progress: `grep -h EVAL_PROGRESS <OUT_DIR>/logs/worker_*.log | tail`.
- Other options:
  - scenes and tasks: `TASK_CONFIG=demo_randomized`, `TASKS="adjust_bottle stamp_seal"`;
  - episodes and videos: `TEST_NUM=50`, `SAVE_VIDEOS=1`;
  - checkpoint selection:
    - LiLa: `EPOCH=10`, or `CHECKPOINT=/path/to/checkpoint_xxx.pt`;
    - pi0.5: `STEP=10000`, `EXP_NAME=...`, or `CHECKPOINT=/path/to/eval/<step>`.
- **Duration**: 50 tasks × 100 episodes take roughly 1–2 days on 4 GPUs (long tasks such as blocks_ranking run up
  to 1200 steps per episode). Prefer a non-preemptible partition.
- Evaluation does not need an X display; disconnecting SSH does not affect runs started with `BACKGROUND=true`.

**When comparing versions**, train the baseline and WorldLens on the same GPU type and evaluate them on the same
GPU type; compare per-task results, not only the average. See section 4 of
[docs/insights_and_roadmap.md](docs/insights_and_roadmap.md) for why.

---

## 6. Configuration

### 6.1 WorldLens V7.12 (same on both backbones)

| Item | Value | LiLa key (`lila/configs/robotwin50_worldlens_v712.yaml`) | pi0.5 (`pi05/src/openpi/worldlens/config.py`) |
|---|---|---|---|
| World encoding | frozen DINOv3 layer −4 → frame-to-frame differences of the Q-Former state | `model.worldlens.world_encoding: state_delta`, `dino_target_layer: -4` | `dino_layer=-4` |
| Q-Former | 8 queries × 16 dims (= 128), hidden 256, 2 layers, 4 heads | `model.worldlens.qformer.*` | `qformer_*` |
| Action path | last action-expert layer (after final norm) → MLP → 128 dims | `action_target_layer: final`, `residual_dim: 128` | `residual_dim=128` |
| Path encoding | 1/L time channel, depth-2 log-signature, graded_soft normalization (ρ = 1) | `time_channel`, `logsig_depth`, `signature_normalization` | `time_channel`, `signature_rho` |
| Score / temperature | negative squared L2 / 0.07 | `signature_score: neg_l2`, `training.worldlens_temperature` | `temperature` |
| FiLM | off | `world_condition.enabled: false` | not implemented |
| Negatives | 1 same-episode path (≥ 2L away) + 4 cross-episode paths | `worldlens_negative_mode: episode_balanced`, `worldlens_num_same_episode_negatives: 1`, `worldlens_num_cross_episode_negatives: 4`, `worldlens_negative_exclusion_multiplier: 2`, `worldlens_reuse_world_signatures: true` | `num_same_episode_negatives`, `num_cross_episode_negatives`, `negative_exclusion_multiplier` |
| Scales | {1, 2, 4, 8, 16}, one per batch | `worldlens_scales`, `worldlens_scale_sampling: batch_uniform` | `scales` |
| Anchors | ~1/8 of the samples, balanced over tasks → episodes | `worldlens_sample_ratio: 0.125`, `worldlens_sampling_balance: task_episode` | `max(round(B/8), 8)` = 8 at batch 32 (or `--anchors-per-batch`) |
| Loss weight | λ = 0.01, linear warmup over the first 5% of steps | `training.lambda_worldlens`, `worldlens_warmup_ratio` | `lambda_worldlens`, `warmup_ratio` |
| WorldLens module LR | LiLa: same as the model; pi0.5: policy LR × 4 | `worldlens_qformer_lr_scale: 1.0` | `lr_scale=4.0` |

The pi0.5 port differs from the LiLa version in a few places (fixed anchor count, paths zero-padded to 17
frames, WorldLens module LR × 4, …). The reasons are in [docs/pi05_port.md](docs/pi05_port.md).

### 6.2 LiLa training

`robotwin50_worldlens_v712.yaml` is identical to the 10-task `robotwin_worldlens_v712.yaml` (the 73.2% run)
except for the data fields (`task_set: 50` and paths). `robotwin50_baseline.yaml` differs from it only by
`model.worldlens.enabled: false`.

| Item | Value |
|---|---|
| Data | `data_mode: both` (clean + randomized), 50 + 200 per task; head camera 320×240; 32-step action chunks, the first 16 are executed |
| Model | DINOv3 ViT-L (layers −12/−8/−4 concatenated) + action expert (12 layers, 768 dims, 8 heads); flow matching + future feature (weight 0.5) + task condition |
| Optimization | AdamW (β 0.9/0.99, wd 0.01), batch 128, lr 2e-4 cosine to 5e-5, 12 epochs, grad clip 1.0, seed 42 |
| Checkpoints | every 2 epochs |

### 6.3 pi0.5 training

`pi05_robotwin50` (baseline) / `pi05_robotwin50_worldlens` in `pi05/src/openpi/training/config.py`:

| Item | Value (adapted from RoboTwin `pi05_aloha_full_base`) |
|---|---|
| Initialization | `pi05_base` |
| Fine-tuning | full |
| Batch / steps | 32 (global) / 30,000 |
| Optimization | AdamW (β1 0.9, β2 0.95, wd 1e-10, grad clip 1.0), cosine lr: 1k warmup, peak 2.5e-5, decay to 2.5e-6 (decay_steps 30k) |
| EMA | 0.99 |
| Data | 50 tasks × 50 demo_clean episodes (no randomized data); state = joint angles q[t], actions = q[t+1..t+50] (delta joint actions); three cameras; prompt = episode instruction; `adapt_to_pi=False`; quantile normalization |
| Checkpoints | every 10k steps and the last step |
| Parallelism | FSDP group 2 by default (1 for single-GPU launcher); override `FSDP_DEVICES` for hardware |

Only the two Full SFT configs above are supported for RoboTwin pi0.5.

### 6.4 Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `WORLDLENS_DATA` | `<repo>/data` | data root (output of section 3) |
| `WORLDLENS_CKPT` | `<repo>/checkpoints` | pretrained weights |
| `WORLDLENS_RUNS` | `<repo>/runs` | training outputs and evaluation results |
| `ROBOTWIN_ROOT` | `<repo>/third_party/RoboTwin` | RoboTwin 2.0 code |
| `DINO_MODEL` | `$WORLDLENS_CKPT/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 |
| `PI05_BASE_PARAMS` | `gs://openpi-assets/checkpoints/pi05_base/params` | pi0.5 initialization (can be a local directory) |
| `OPENPI_DATA_HOME` | `$WORLDLENS_CKPT/openpi` | openpi download cache (tokenizer, …) |
| `LILA_PYTHON` / `PI05_PYTHON` | `lila/.venv/bin/python` / `pi05/.venv/bin/python` | set if the environments live elsewhere |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `false` | keep `false` on shared GPUs; `true` is slightly faster on exclusive GPUs |

---

## 7. Troubleshooting

**DINOv3 download returns 403**: the model is gated; see section 2, or use ModelScope.

**pi0.5 runs out of memory at start (RESOURCE_EXHAUSTED)**: try two 80 GB GPUs with `FSDP_DEVICES=2`,
or four 40/48 GB GPUs with `FSDP_DEVICES=4`. If other processes share the GPUs, keep
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Actual fit must be checked with a smoke test.

**pi0.5 is slow**: check with `nvidia-smi topo -m` that the GPUs are on the same NUMA node or connected by NVLink.
With low inter-GPU bandwidth, FSDP becomes communication-bound. On RTX 6000 Ada, 4 GPUs across NUMA nodes were
about 2× slower than 4 GPUs on one node in a historical test (10.5 vs 4.8 s/step; not a Full SFT benchmark).

**The first step is very slow**: JAX is compiling; a few minutes is normal. Compiled programs are cached in
`~/.cache/jax` (change with `JAX_COMPILATION_CACHE_DIR`).

**Evaluation workers fail with `XIO: fatal IO error`**: the process inherited a `DISPLAY` forwarded by SSH/VS Code
and crashed when the session closed. The evaluation scripts already `unset DISPLAY`; do the same when calling
`eval_vla_bridge.py` by hand.

**Evaluation reports `server died`**: see `<OUT_DIR>/logs/server_<i>.log`. A common cause is a config/checkpoint
mismatch, e.g. loading a checkpoint from the other mode or a historical training recipe.

**LiLa training reports `Missing: .../taskcond/meta.json`**: section 3.3 has not been run yet.

---

## 8. Documentation

The documents in `docs/` are written in Chinese.

| Document | Content |
|---|---|
| [docs/insights_and_roadmap.md](docs/insights_and_roadmap.md) | what WorldLens is, version history, validated ideas and findings, the plan after V7.16, the current plan |
| [docs/v7_series_summary_2026-10-03.md](docs/v7_series_summary_2026-10-03.md) | full record of V6.4 → V7.18: all evaluations, training metrics, offline probes, hardware variance, metric definitions |
| [docs/pi05_port.md](docs/pi05_port.md) | the pi0.5 port: what is identical to and different from the LiLa version, verification, fixed bugs |
| `lila/docs/` | design notes of earlier versions (V6.3, V6.6, V7.1) |

## Acknowledgements and licenses

- `lila/` is based on [LiLa-WAM](https://github.com/teee000/LiLa-WAM).
- `pi05/` is based on Physical Intelligence's [openpi](https://github.com/Physical-Intelligence/openpi)
  (Apache-2.0, see `pi05/LICENSE`; Gemma terms in `pi05/LICENSE_GEMMA.txt`).
- Simulation and data come from [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin).
- DINOv3 weights are subject to Meta's DINOv3 license.
