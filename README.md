# WorldLens

WorldLens 是一个只在训练时使用的辅助损失：让 VLA 的动作表示（action expert 隐状态）去对齐多尺度的"世界变化"
（冻结 DINOv3 特征经 Q-Former 压成的状态轨迹），用 log-signature 编码路径、InfoNCE 对比学习。推理时不使用，
不增加任何推理开销。本项目之前叫 **LAVA**。

本仓库在两个 backbone 上实现同一个 WorldLens（默认版本 **V7.12**），都在 **RoboTwin 2.0 全部 50 个任务**上联合训练
（一个模型学 50 个任务）、在 50 个任务上评测：

| | `lila/` | `pi05/` |
|---|---|---|
| Backbone | LiLa-WAM（PyTorch） | pi0.5（Physical Intelligence openpi，**JAX**） |
| 训练数据 | **clean + randomized**：每任务 50 条 demo_clean + 200 条 demo_randomized | **只用 clean**：每任务 50 条 demo_clean（RoboTwin 排行榜的训练数据），不用 randomized |
| 训练配方 | 与之前 10 任务实验相同：Stage 1，12 epoch，batch 128，lr 2e-4 → 5e-5 | RoboTwin 官方 `pi05_aloha_full_base`：全量微调，batch 64，20k 步 |
| Baseline | 同一配置关掉 WorldLens | 同一配置不加 WorldLens 损失 |
| WorldLens | V7.12：λ=0.01，约 1/8 样本做 anchor，1 同 episode + 4 跨 episode 负样本 | 同左（batch 64 → 每 batch 8 个 anchor） |

10 任务上的已有结果：LiLa-WAM baseline 68.6% → **+WorldLens V7.12 73.2%**（详见 [docs/](docs/)）。

脚本只有训练和评测两类，按 `scripts/robotwin/<backbone>/{train,eval}/` 组织，用 `MODE=worldlens|baseline` 选择
WorldLens 或 baseline。环境、权重、数据的准备都是下面可以直接复制的命令。

---

## 目录

- [0. 仓库结构](#0-仓库结构)
- [1. 环境准备](#1-环境准备)
- [2. 下载权重](#2-下载权重)
- [3. 准备数据](#3-准备数据)
- [4. 训练](#4-训练)
- [5. 评测](#5-评测)
- [6. 配置说明](#6-配置说明)
- [7. 常见问题](#7-常见问题)
- [8. 文档索引](#8-文档索引)

---

## 0. 仓库结构

```
WorldLens/
├── README.md
├── scripts/robotwin/
│   ├── lila/{train,eval}/       LiLa 的训练 / RoboTwin 仿真评测脚本
│   └── pi05/{train,eval}/       pi0.5 的训练 / 仿真评测脚本（评测协议与 LiLa 相同）
├── docs/                        实验总结、结论、路线图、pi0.5 移植说明
├── lila/                        LiLa-WAM + WorldLens（PyTorch）
│   ├── train.py                 训练入口
│   ├── models/vla_model_fm.py   模型；WorldLens 的实现都在这里
│   ├── dataloader/dataset.py    RoboTwin 数据集、WorldLens 的 anchor / 负样本采样（pi0.5 也复用它）
│   ├── configs/
│   │   ├── robotwin50_worldlens_v712.yaml   ★ 50 任务 WorldLens V7.12（默认）
│   │   ├── robotwin50_baseline.yaml         ★ 50 任务 LiLa-WAM baseline（只差 WorldLens 开关）
│   │   └── robotwin_worldlens_v*.yaml       历史版本（10 任务，V6.1 – V7.20）
│   ├── eval_vla_bridge.py       RoboTwin 评测循环（两个 backbone 共用）
│   ├── utils/                   数据清洗、LiLa 训练视图、task condition
│   └── tests/                   单元测试
└── pi05/                        openpi + WorldLens（JAX）
    ├── src/openpi/worldlens/    WorldLens 的 JAX 实现、pi0.5 模型、数据读取
    ├── src/openpi/training/config.py   配置 pi05_robotwin50 / pi05_robotwin50_worldlens（及 *_lora）
    ├── scripts/train_worldlens_jax.py  训练入口
    ├── robotwin_client/         评测 bridge 的 pi0.5 客户端
    └── assets/robotwin/robotwin50_clean/norm_stats.json   pi0.5 归一化统计（已算好）
```

---

## 1. 环境准备

需要：Linux，NVIDIA GPU（CUDA 12.x 驱动），`python3.10`，`git`，`unzip`，[`uv`](https://docs.astral.sh/uv/)
（`pip install --user uv`）。

### 1.1 路径

两个脚本都用下面几个环境变量，默认都在仓库目录里。大文件放到别的盘时，在 `~/.bashrc` 里设置：

```bash
export WORLDLENS_DATA=/path/to/big_disk/worldlens/data         # 数据
export WORLDLENS_CKPT=/path/to/big_disk/worldlens/checkpoints  # 预训练权重
export WORLDLENS_RUNS=/path/to/big_disk/worldlens/runs         # 训练输出、评测结果
export ROBOTWIN_ROOT=/path/to/RoboTwin                          # RoboTwin 代码（默认 <repo>/third_party/RoboTwin）
```

下面的命令都在仓库根目录执行，并假设已经设置好这几个变量（没设置就用默认值）：

```bash
cd WorldLens
export WORLDLENS_DATA=${WORLDLENS_DATA:-$PWD/data} WORLDLENS_CKPT=${WORLDLENS_CKPT:-$PWD/checkpoints}
export ROBOTWIN_ROOT=${ROBOTWIN_ROOT:-$PWD/third_party/RoboTwin}
```

### 1.2 RoboTwin 2.0（仿真评测需要）

```bash
git clone --branch stable_2.0 https://github.com/RoboTwin-Platform/RoboTwin.git $ROBOTWIN_ROOT
cd $ROBOTWIN_ROOT/assets
for name in background_texture embodiments objects; do            # 仿真资产，约 10 GB
  huggingface-cli download TianxingChen/RoboTwin2.0 $name.zip --repo-type dataset --local-dir . && unzip -q $name.zip && rm $name.zip
done
cd $ROBOTWIN_ROOT && python3 script/update_embodiment_config_path.py && cd -
```

必须是 `stable_2.0` 分支（评测 bridge 依赖它的 `task_config/` 目录结构）。

### 1.3 LiLa 环境（LiLa 训练 + 两个 backbone 的仿真评测）

```bash
python3.10 -m venv lila/.venv
PY=$PWD/lila/.venv/bin/python
$PY -m pip install -U pip "setuptools<70" wheel
$PY -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
$PY -m pip install "transformers==5.0.0rc0" omegaconf accelerate h5py pytest opencv-python-headless \
  "numpy<2" tqdm matplotlib pillow safetensors huggingface_hub scipy

# ---- 以下是仿真评测需要的（只训练可以跳过）----
$PY -m pip install transforms3d==0.4.2 sapien==3.0.0b1 scipy==1.10.1 mplib==0.2.1 gymnasium==0.29.1 \
  trimesh==4.4.3 open3d==0.18.0 imageio imageio-ffmpeg pydantic zarr "pyglet<2" moviepy termcolor av pyyaml
# RoboTwin 官方 script/_install.sh 里对 sapien / mplib 的两处补丁
SAPIEN_DIR=$($PY -c 'import sapien, os; print(os.path.dirname(sapien.__file__))')
sed -i -E 's/("r")(\))( as)/\1, encoding="utf-8") as/g' $SAPIEN_DIR/wrapper/urdf_loader.py
MPLIB_DIR=$($PY -c 'import mplib, os; print(os.path.dirname(mplib.__file__))')
sed -i -E 's/(if np.linalg.norm\(delta_twist\) < 1e-4 )(or collide )(or not within_joint_limit:)/\1\3/g' $MPLIB_DIR/planner.py
git clone --branch v0.7.8 --depth 1 https://github.com/NVlabs/curobo.git $ROBOTWIN_ROOT/envs/curobo
(cd $ROBOTWIN_ROOT/envs/curobo && $PY -m pip install -e . --no-build-isolation)
$PY -m pip install warp-lang==1.12.0
$PY -m pip install -e pi05/packages/openpi-client                # pi0.5 评测客户端
```

CUDA 不是 12.8 时把 `cu128` 换成对应版本（如 `cu126`）。

检查：`cd lila && .venv/bin/python -m pytest -q tests && cd ..`，预期 `239 passed, 2 skipped`
（跳过的两个需要原 LAVA 仓库的 git 历史）。

### 1.4 pi0.5 环境（openpi，JAX）

```bash
cd pi05 && GIT_LFS_SKIP_SMUDGE=1 uv sync && uv pip install h5py && cd ..
pi05/.venv/bin/python -c "import jax, openpi.worldlens.pi0_worldlens; print(jax.devices())"   # 应列出 GPU
```

装在 `pi05/.venv`（Python 3.11，JAX 0.5.3 + CUDA 12）。WorldLens 的代码随 openpi 一起装好。

---

## 2. 下载权重

**DINOv3 ViT-L/16**（WorldLens 的冻结世界编码器，也是 LiLa 的视觉编码器）。HuggingFace 上是 gated 模型：先在
<https://huggingface.co/facebook/dinov3-vitl16-pretrain-lvd1689m> 申请，然后：

```bash
huggingface-cli login
huggingface-cli download facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir $WORLDLENS_CKPT/dinov3-vitl16-pretrain-lvd1689m
```

HF 访问不了时用 ModelScope（不需要申请）：

```bash
pip install --user modelscope
python3 -c "from modelscope import snapshot_download as d; d('facebook/dinov3-vitl16-pretrain-lvd1689m', local_dir='$WORLDLENS_CKPT/dinov3-vitl16-pretrain-lvd1689m')"
```

**pi05_base**（pi0.5 初始化，只有 pi0.5 需要）：训练开始时 openpi 会自动从 `gs://openpi-assets` 下载。
**计算节点不能上网时**，在登录节点提前下载，然后让训练读本地目录：

```bash
OPENPI_DATA_HOME=$WORLDLENS_CKPT/openpi pi05/.venv/bin/python -c "
from openpi.shared import download
download.maybe_download('gs://openpi-assets/checkpoints/pi05_base/params')
download.maybe_download('gs://big_vision/paligemma_tokenizer.model', gs={'token': 'anon'})"
export PI05_BASE_PARAMS=$WORLDLENS_CKPT/openpi/openpi-assets/checkpoints/pi05_base/params
```

---

## 3. 准备数据

数据来自 HuggingFace 数据集 [`TianxingChen/RoboTwin2.0`](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0)，
机器人 aloha-agilex。每个任务两个 zip：`aloha-agilex_clean_50.zip`（50 条 clean）和
`aloha-agilex_randomized_500.zip`（500 条 domain randomization）。

### 3.1 下载、解压、清洗（两个 backbone 都需要）

```bash
RAW=$WORLDLENS_DATA/robotwin_raw; DATA=$WORLDLENS_DATA/robotwin50

# (1) 下载 50 个任务的 zip（只跑 pi0.5 时去掉 randomized 那一项，只下 clean）
huggingface-cli download TianxingChen/RoboTwin2.0 --repo-type dataset --local-dir $RAW \
  --include "dataset/*/aloha-agilex_clean_50.zip" "dataset/*/aloha-agilex_randomized_500.zip"

# (2) 只解压 data/ 和 instructions/，整理成 <task>/demo_{clean,randomized}/{data,instructions}
for zip in $RAW/dataset/*/aloha-agilex_*.zip; do
  task=$(basename $(dirname $zip)); name=$(basename $zip .zip)
  split=$([[ $name == *clean* ]] && echo demo_clean || echo demo_randomized)
  [[ -d $DATA/$task/$split/data ]] && continue
  unzip -q -o $zip "$name/data/*" "$name/instructions/*" -d $DATA/$task/.tmp
  mkdir -p $DATA/$task/$split && mv $DATA/$task/.tmp/$name/{data,instructions} $DATA/$task/$split/ && rm -rf $DATA/$task/.tmp
done

# (3) 删除 outlier（关节角超出 ±π 的 429 条，和之前所有实验一致）
grep -oE "/data/[a-z0-9_]+/demo_(clean|randomized)/data/episode[0-9]+\.hdf5" "lila/utils/outlier_files 500-all.txt" \
  | sed 's#^/data/##' | sort -u | while read -r rel; do
    rm -f "$DATA/$rel" "$DATA/${rel%/data/*}/instructions/$(basename $rel .hdf5).json"; done

# (4) 去掉静止片段（LiLa-WAM 的工具，原地修改 HDF5）
(cd lila && .venv/bin/python utils/clean_dataset_stationary.py --dataset_dir $DATA --data_mode both --report_dir $DATA/.cleaning_report)

# (5) 确认：clean 应为 2466 条（50×50 减 34 条 outlier）
find $DATA -path "*demo_clean/data/*.hdf5" | wc -l
```

zip 处理完可以删掉（`rm -rf $RAW`）。

每个 episode 的格式（`<task>/demo_{clean,randomized}/data/episode<N>.hdf5`）：

| 字段 | 内容 |
|---|---|
| `joint_action/vector` | (T, 14) 关节角：左臂 6 + 左夹爪 1 + 右臂 6 + 右夹爪 1 |
| `endpose/*` | 末端位姿和夹爪（LiLa 的 state） |
| `observation/{head,left,right}_camera/rgb` | 每帧一段 JPEG 字节 |
| `<task>/demo_*/instructions/episode<N>.json` | 语言指令（seen / unseen），pi0.5 用作 prompt |

### 3.2 LiLa 的训练视图（只有 LiLa 需要）

```bash
PY=lila/.venv/bin/python
# (1) 每任务 50 clean + 恰好 200 randomized 的软链接视图（不复制数据）+ LiLa 的归一化统计
$PY lila/utils/build_robotwin_subset.py --source $WORLDLENS_DATA/robotwin50 \
  --output $WORLDLENS_DATA/robotwin50_mix200 --assets-dir $WORLDLENS_DATA/robotwin50_mix200_assets \
  --clean-per-task 50 --randomized-per-task 200
# (2) 每个任务的 task condition 向量（DINOv3 末帧 CLS − 首帧 CLS，任务内平均），1 张 GPU，约 10–20 分钟
(cd lila && CUDA_VISIBLE_DEVICES=0 .venv/bin/python utils/precompute_task_cond.py \
  --config configs/robotwin50_worldlens_v712.yaml --dataset_dir $WORLDLENS_DATA/robotwin50_mix200 \
  --output_dir $WORLDLENS_DATA/robotwin50_mix200_assets/taskcond \
  --checkpoint_path $WORLDLENS_CKPT/dinov3-vitl16-pretrain-lvd1689m)
```

randomized 按 episode 编号顺序选，跳过关节动作越界的 episode。这和之前 10 任务实验的选取规则完全相同。

### 3.3 pi0.5 的归一化统计（一般不用做）

仓库已带 `pi05/assets/robotwin/robotwin50_clean/norm_stats.json`（由 3.1 得到的 2466 条 clean episode 算出）。
只有改了数据处理时才需要重算：

```bash
(cd pi05 && JAX_PLATFORMS=cpu .venv/bin/python scripts/compute_norm_stats_robotwin.py --config pi05_robotwin50 \
  --data-dir $WORLDLENS_DATA/robotwin50 --task-set 50 --data-mode clean)
```

### 3.4 准备好后的目录

```
$WORLDLENS_DATA/
├── robotwin50/                      3.1（pi0.5 只读其中的 demo_clean）
│   └── <task>/demo_{clean,randomized}/{data,instructions}/
├── robotwin50_mix200/               3.2 的软链接视图（LiLa）
└── robotwin50_mix200_assets/
    ├── stat-robotwin50-mix200.json  LiLa 归一化统计
    └── taskcond/<task>/task_cond.npy
$WORLDLENS_CKPT/
├── dinov3-vitl16-pretrain-lvd1689m/
└── openpi/...                       （可选）pi05_base 本地副本
```

---

## 4. 训练

```bash
# LiLa（单卡）
MODE=baseline  GPUS=0 BACKGROUND=true bash scripts/robotwin/lila/train/train.sh
MODE=worldlens GPUS=1 BACKGROUND=true bash scripts/robotwin/lila/train/train.sh

# pi0.5（单进程多卡）
MODE=baseline  GPUS=0,1,2,3 BACKGROUND=true bash scripts/robotwin/pi05/train/train.sh
MODE=worldlens GPUS=4,5,6,7 BACKGROUND=true bash scripts/robotwin/pi05/train/train.sh
```

`BACKGROUND=true` 会用 nohup 后台运行，打印 PID 和日志路径。加 `--dry-run` 只打印命令、不运行，可以先检查路径对不对。

### 4.1 LiLa

- 原实验在 1 张 H100 NVL 上，batch 128，显存峰值约 18 GB。
- 输出：`$WORLDLENS_RUNS/lila/stage1/<RUN_NAME>/`，RUN_NAME 默认为 `robotwin50_baseline` / `robotwin50_worldlens_v712`。
  - `sft_*/log/train_loss_*.csv`：每步一行。指标含义见 [docs/v7_series_summary 第 7 节](docs/v7_series_summary_2026-10-03.md)。
  - `checkpoint_<RUN_NAME>_epoch_<n>.pt`：每 2 个 epoch 一个。
  - `train_stage1_<时间>.log`：运行日志，旁边的 `.commit` 记录代码版本（git commit）。
- **断点续训**：用同样的参数再运行一次，会自动从最新 checkpoint 继续，适合会被抢占的集群。
- 版本对比一律看 **Stage 1 最终 epoch（12）**。
- **耗时**：10 任务（约 2500 条 episode）在 H100 NVL 上约 12.5 小时；50 任务约 12500 条 episode，12 个 epoch 估计
  2.5–3 天（单卡 H100）。

常用变体：

```bash
MODE=worldlens bash scripts/robotwin/lila/train/train.sh training.lambda_worldlens=0.017     # 任意 OmegaConf 覆盖
MODE=worldlens BATCH_SIZE=64 GRAD_ACCUM_STEPS=2 bash scripts/robotwin/lila/train/train.sh     # 显存不够（anchor 数会变成 8）
MODE=worldlens STAGE=stage2 bash scripts/robotwin/lila/train/train.sh                         # Stage 2：从 epoch 12 初始化，4 epoch，lr 4e-5
MODE=worldlens VERSION=v720 bash scripts/robotwin/lila/train/train.sh                         # 其他版本（需先建 configs/robotwin50_worldlens_v720.yaml）
```

### 4.2 pi0.5

- `GPUS` 里的卡全部使用，batch 64 要能被卡数整除。
- **显存**：官方配置 `fsdp_devices=1`，每张卡放完整参数和优化器状态，需要 **80 GB** 卡（A100/H100 80G、H200）。
  40/48 GB 的卡加 `FSDP_DEVICES=4`（或 8），把参数分片到多张卡。这只改变参数存放位置，计算完全相同。
- **第一次在新集群上跑，先做冒烟测试**（20 步，不保存，几分钟能看到 loss、显存和速度；第一步要编译几分钟）：
  ```bash
  MODE=worldlens GPUS=0,1,2,3 SMOKE=true bash scripts/robotwin/pi05/train/train.sh
  ```
- 输出：`$WORLDLENS_RUNS/pi05/<config>/<EXP_NAME>/`，EXP_NAME 默认为 `baseline_v1` / `worldlens_v1`：
  - `train_log.jsonl`：每 100 步一行（loss、grad_norm、sec_per_step；WorldLens 还有 worldlens_loss、worldlens_candidate_acc 等）。
    看进度：`tail -f $WORLDLENS_RUNS/pi05/pi05_robotwin50_worldlens/worldlens_v1/train_log.jsonl`
  - `<step>/`：最新的完整训练状态，续训用，只保留一个。
  - `eval/<step>/`：每次保存的推理权重（10k、20k 和最后一步），评测直接用。
  - 运行日志：`$WORLDLENS_RUNS/pi05/logs/`。
- **断点续训**：加 `RESUME=true`。
- 改 WorldLens 超参：在命令后追加，例如 `--lambda-worldlens 0.005`、`--anchors-per-batch 16`、`--worldlens-lr-scale 1`。
- 官方 LoRA 配方（batch 32，30k 步）：`LORA=true`（评测时也要加 `LORA=true`）。

### 4.3 在 Slurm 上

```bash
sbatch --gres=gpu:1 --cpus-per-task=16 --mem=64G --time=3-00:00:00 --requeue -o %x-%j.out \
  --wrap "MODE=worldlens GPUS=0 bash scripts/robotwin/lila/train/train.sh"
sbatch --gres=gpu:4 --cpus-per-task=32 --mem=256G --time=3-00:00:00 -o %x-%j.out \
  --wrap "MODE=worldlens GPUS=0,1,2,3 FSDP_DEVICES=4 bash scripts/robotwin/pi05/train/train.sh"
```

（再加上集群要求的 `--account/--partition/--qos`。）LiLa 被抢占重排队后会自动续训。pi0.5 重新提交时加 `RESUME=true`。
`WORLDLENS_*` 目录和 `-o` 日志都要放在计算节点能看到的共享盘上：登录节点的 `/tmp` 计算节点看不到，任务会在约 1 秒后
失败，而且没有日志。

---

## 5. 评测

协议（两个 backbone 相同，也是 RoboTwin 排行榜的协议）：50 个任务，`demo_clean`，unseen 指令，**每任务 100 次**，seed 0。

```bash
MODE=baseline  GPUS=0,1,2,3 BACKGROUND=true bash scripts/robotwin/lila/eval/eval.sh   # 默认 Stage 1 epoch 12
MODE=worldlens GPUS=4,5,6,7 BACKGROUND=true bash scripts/robotwin/lila/eval/eval.sh
MODE=baseline  GPUS=0,1,2,3 BACKGROUND=true bash scripts/robotwin/pi05/eval/eval.sh   # 默认最新的 eval/<step>
MODE=worldlens GPUS=4,5,6,7 BACKGROUND=true bash scripts/robotwin/pi05/eval/eval.sh
```

- `GPUS` 里每个 ID 起一个仿真 worker，任务按 round-robin 分配。pi0.5 还会在每张卡上起一个策略服务。同一张卡可以写多次
  （如 `0,0,1,1`），让每张卡跑 2 个 worker。
- 结果：`<OUT_DIR>/summary.txt`（逐任务成功率和平均值）。OUT_DIR 启动时会打印，默认在 `$WORLDLENS_RUNS/eval/{lila,pi05}/...`。
- 进度：`grep -h EVAL_PROGRESS <OUT_DIR>/logs/worker_*.log | tail`。
- 其他选项：
  - 场景与任务：`TASK_CONFIG=demo_randomized`、`TASKS="adjust_bottle stamp_seal"`。
  - 回合数与录像：`TEST_NUM=50`、`SAVE_VIDEOS=1`。
  - 选 checkpoint：
    - LiLa：`EPOCH=10`，或 `CHECKPOINT=/path/to/checkpoint_xxx.pt`。
    - pi0.5：`STEP=10000`、`EXP_NAME=...`，或 `CHECKPOINT=/path/to/eval/<step>`。
- **耗时**：50 任务 × 100 次，4 张卡大约 1–2 天（blocks_ranking 等长任务每回合最多 1200 步）。尽量放在不会被抢占的分区。
- 评测不依赖 X 显示，SSH 断开不影响 `BACKGROUND=true` 启动的评测。

**比较版本时**：baseline 和 WorldLens 要在同一种 GPU 上训练、同一种 GPU 上评测；看逐任务结果，不要只看平均。
原因见 [docs/insights_and_roadmap.md 第 4 节](docs/insights_and_roadmap.md#4-方法论上的结论以后做实验都适用)。

---

## 6. 配置说明

### 6.1 WorldLens V7.12（两个 backbone 相同）

| 项 | 值 | LiLa 配置键（`lila/configs/robotwin50_worldlens_v712.yaml`） | pi0.5（`pi05/src/openpi/worldlens/config.py`） |
|---|---|---|---|
| 世界编码 | 冻结 DINOv3 第 -4 层 → Q-Former 状态的帧间差分 | `model.worldlens.world_encoding: state_delta`、`dino_target_layer: -4` | `dino_layer=-4` |
| Q-Former | 8 query × 16 维（=128），隐藏 256，2 层，4 头 | `model.worldlens.qformer.*` | `qformer_*` |
| 动作侧 | action expert 最后一层（final norm 后）→ MLP → 128 维 | `action_target_layer: final`、`residual_dim: 128` | `residual_dim=128` |
| 路径编码 | 1/L time channel，depth-2 log-signature，graded_soft（ρ=1） | `time_channel`、`logsig_depth`、`signature_normalization` | `time_channel`、`signature_rho` |
| 打分 / 温度 | 负平方 L2 / 0.07 | `signature_score: neg_l2`、`training.worldlens_temperature` | `temperature` |
| FiLM | 关 | `world_condition.enabled: false` | 不实现 |
| 负样本 | 1 条同 episode（距离 ≥ 2L）+ 4 条跨 episode | `worldlens_negative_mode: episode_balanced`、`worldlens_num_same_episode_negatives: 1`、`worldlens_num_cross_episode_negatives: 4`、`worldlens_negative_exclusion_multiplier: 2`、`worldlens_reuse_world_signatures: true` | `num_same_episode_negatives`、`num_cross_episode_negatives`、`negative_exclusion_multiplier` |
| 尺度 | {1, 2, 4, 8, 16}，每个 batch 一个 | `worldlens_scales`、`worldlens_scale_sampling: batch_uniform` | `scales` |
| anchor | 约 1/8 的样本，按任务 → episode 均衡 | `worldlens_sample_ratio: 0.125`、`worldlens_sampling_balance: task_episode` | `anchor_ratio=0.125`（或 `--anchors-per-batch`） |
| 损失权重 | λ = 0.01，前 5% 步数线性预热 | `training.lambda_worldlens`、`worldlens_warmup_ratio` | `lambda_worldlens`、`warmup_ratio` |
| WorldLens 模块学习率 | LiLa：与主模型相同；pi0.5：主学习率 × 4 | `worldlens_qformer_lr_scale: 1.0` | `lr_scale=4.0` |

pi0.5 版和 LiLa 版有几处不同：固定 anchor 数、路径补零到 17 帧、WorldLens 模块学习率 × 4 等。原因见
[docs/pi05_port.md](docs/pi05_port.md)。

### 6.2 LiLa 训练

`robotwin50_worldlens_v712.yaml` 与 10 任务的 `robotwin_worldlens_v712.yaml`（73.2% 那次）只差数据字段
（`task_set: 50` 和路径）。`robotwin50_baseline.yaml` 与它只差 `model.worldlens.enabled: false`。

| 项 | 值 |
|---|---|
| 数据 | `data_mode: both`（clean + randomized），每任务 50 + 200；头部相机 320×240；32 步动作 chunk，执行前 16 步 |
| 模型 | DINOv3 ViT-L（第 -12/-8/-4 层拼接）+ action expert（12 层，768 维，8 头）；flow matching + future feature（权重 0.5）+ task condition |
| 优化 | AdamW（β 0.9/0.99，wd 0.01），batch 128，lr 2e-4 cosine 到 5e-5，12 epoch，梯度裁剪 1.0，seed 42 |
| 保存 | 每 2 个 epoch |

### 6.3 pi0.5 训练

`pi05/src/openpi/training/config.py` 里的 `pi05_robotwin50`（baseline）/ `pi05_robotwin50_worldlens`：

| 项 | 值（= RoboTwin 官方 `pi05_aloha_full_base`） |
|---|---|
| 初始化 | `pi05_base` |
| 微调方式 | 全量 |
| batch / 步数 | 64 / 20,000 |
| 优化 | AdamW（β1 0.9，β2 0.95，wd 1e-10，梯度裁剪 1.0），cosine lr：1k warmup，峰值 2.5e-5，衰减到 2.5e-6（decay_steps 30k） |
| EMA | 0.99 |
| 数据 | 50 任务 × 50 条 demo_clean（不用 randomized）；state = 关节角 q[t]，actions = q[t+1..t+50]（delta 关节动作）；三个相机；prompt = episode 指令；`adapt_to_pi=False`；quantile 归一化 |
| 保存 | 每 10k 步和最后一步 |
| 并行 | 数据并行；`FSDP_DEVICES` 可选参数分片（官方 = 1） |

可选的 `*_lora` 配置 = 官方 `pi05_base_aloha_lora`：gemma_2b_lora + gemma_300m_lora，batch 32，30k 步。

### 6.4 环境变量

| 变量 | 默认 | 含义 |
|---|---|---|
| `WORLDLENS_DATA` | `<repo>/data` | 数据根目录（第 3 节的输出） |
| `WORLDLENS_CKPT` | `<repo>/checkpoints` | 预训练权重 |
| `WORLDLENS_RUNS` | `<repo>/runs` | 训练输出、评测结果 |
| `ROBOTWIN_ROOT` | `<repo>/third_party/RoboTwin` | RoboTwin 2.0 代码 |
| `DINO_MODEL` | `$WORLDLENS_CKPT/dinov3-vitl16-pretrain-lvd1689m` | DINOv3 |
| `PI05_BASE_PARAMS` | `gs://openpi-assets/checkpoints/pi05_base/params` | pi0.5 初始化权重（可改为本地目录） |
| `OPENPI_DATA_HOME` | `$WORLDLENS_CKPT/openpi` | openpi 下载缓存（tokenizer 等） |
| `LILA_PYTHON` / `PI05_PYTHON` | `lila/.venv/bin/python` / `pi05/.venv/bin/python` | 环境不在默认位置时指定 |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `false` | 与别人共用 GPU 时保持 false；独占时可设 true |

---

## 7. 常见问题

**DINOv3 下载 403**：这是 gated 模型，见第 2 节，或改用 ModelScope。

**pi0.5 一开始就 OOM（RESOURCE_EXHAUSTED）**：卡不到 80 GB 时加 `FSDP_DEVICES=4`（或 8）。GPU 上有别人的进程时，保持
`XLA_PYTHON_CLIENT_PREALLOCATE=false`。

**pi0.5 很慢**：用 `nvidia-smi topo -m` 确认这些卡在同一个 NUMA 节点上、或有 NVLink。卡间带宽低时 FSDP 会被通信拖慢很多。
在 RTX 6000 Ada 上实测，跨 NUMA 的 4 卡比同 NUMA 的 4 卡慢约 2 倍（LoRA 配方，10.5 vs 4.8 s/step）。

**第一步特别慢**：JAX 在编译，几分钟属正常。编译结果缓存在 `~/.cache/jax`（可用 `JAX_COMPILATION_CACHE_DIR` 改位置）。

**评测 worker 报 `XIO: fatal IO error`**：进程继承了 SSH/VS Code 转发的 `DISPLAY`，会话断开后就会崩溃。评测脚本
已经 `unset DISPLAY`；手动调用 `eval_vla_bridge.py` 时，记得先 `unset DISPLAY`。

**评测时 server died**：看 `<OUT_DIR>/logs/server_<i>.log`。常见原因是配置和 checkpoint 不匹配，例如 LoRA 训练的
权重要加 `LORA=true`。

**LiLa 训练报 `Missing: .../taskcond/meta.json`**：还没做 3.2。

---

## 8. 文档索引

| 文档 | 内容 |
|---|---|
| [docs/insights_and_roadmap.md](docs/insights_and_roadmap.md) | WorldLens 是什么、版本谱系、验证过的想法与结论、V7.16 之后的计划、现在的计划 |
| [docs/v7_series_summary_2026-10-03.md](docs/v7_series_summary_2026-10-03.md) | V6.4 → V7.18 的完整实验记录：全部评测、训练指标、离线 probe、硬件差异、监控指标说明 |
| [docs/pi05_port.md](docs/pi05_port.md) | pi0.5 移植：和 LiLa 版相同与不同的地方、验证记录、修过的 bug |
| `lila/docs/` | 更早版本（V6.3、V6.6、V7.1）的设计说明 |

## 致谢与许可

- `lila/` 基于 [LiLa-WAM](https://github.com/teee000/LiLa-WAM)。
- `pi05/` 基于 Physical Intelligence 的 [openpi](https://github.com/Physical-Intelligence/openpi)（Apache-2.0，见
  `pi05/LICENSE`；Gemma 权重条款见 `pi05/LICENSE_GEMMA.txt`）。
- 仿真与数据来自 [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)。
- DINOv3 权重受 Meta DINOv3 许可约束。
