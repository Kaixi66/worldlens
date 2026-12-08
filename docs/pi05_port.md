# WorldLens on pi0.5（openpi JAX）：移植说明

目标：在 pi0.5 上跑 baseline 和 baseline + WorldLens，两者**只差 WorldLens 损失**；WorldLens 的定义与 LiLa 上的
V7.12 完全一致。

## 1. 代码位置

| 文件 | 作用 |
|---|---|
| `pi05/src/openpi/worldlens/config.py` | `WorldLensConfig`（默认 V7.12：λ=0.01，每 batch 至少 8 个 anchor，1 同 + 4 跨，尺度 {1,2,4,8,16}） |
| `pi05/src/openpi/worldlens/jax_dinov3.py` | 纯 JAX 的冻结 DINOv3 ViT-L/16，直接读 HF safetensors；只做前向，不进 TrainState |
| `pi05/src/openpi/worldlens/jax_worldlens.py` | Q-Former 世界编码器、动作投影 MLP、log-signature、InfoNCE（flax nnx，静态形状） |
| `pi05/src/openpi/worldlens/pi0_worldlens.py` | `Pi0WorldLensConfig` / `Pi0WorldLens`（pi0.5 + `worldlens` 子模块）、权重加载器 |
| `pi05/src/openpi/worldlens/robotwin_data.py` | 直接读 RoboTwin HDF5；**复用 `lila/dataloader/dataset.py` 的数据集和采样代码**，episode、anchor、负样本的采样规则与 LiLa 完全一致 |
| `pi05/src/openpi/worldlens/robotwin_data_jax.py` | 固定形状的 batch（每 batch 恰好 A 个 anchor）、跨 episode 候选 |
| `pi05/scripts/train_worldlens_jax.py` | 训练入口。baseline 直接用 openpi 官方 `train_step`；WorldLens 只换 loss |
| `pi05/src/openpi/training/config.py` | `pi05_robotwin50`、`pi05_robotwin50_worldlens`（仅 Full SFT，global batch 32、30k 步） |
| `pi05/robotwin_client/robotwin_infer.py` | RoboTwin 评测 bridge 的 pi0.5 客户端（websocket 连 `serve_policy.py`） |

## 2. 和 LiLa 版完全相同的部分

- 世界侧：冻结 DINOv3 第 -4 层 patch 特征 → Q-Former（2 层、4 头、隐藏 256、8 query × 16）→ 帧间差分。
- 动作侧：action expert 最后一层、final norm 之后、进入 `action_out_proj` 之前的隐状态 → MLP（1024→128→128）。
  pi0.5 的 action expert 宽度是 1024（LiLa 是 768），所以只有 MLP 输入维度不同。
- 1/L time channel、depth-2 log-signature、graded_soft（ρ=1，L=1 时二阶置零）、负 L2 打分、τ=0.07。
- 负样本：1 条同 episode（距离 ≥ 2L，均匀采样）+ ≤4 条 batch 内其他 episode 的正样本路径。
- 尺度：每个 batch 一个 L，{1, 2, 4, 8, 16} 打乱后循环（`batch_uniform`）。
- anchor 按任务 → episode 均衡的概率抽取（复用 LiLa 的 `_worldlens_episode_probabilities_by_scale`）。
- λ 在前 5% 的优化步数里从 0 线性升到 λ。
- 数据：与 LiLa 同一套去静止片段处理；outlier 在官方 HF 数据上按同一规则（机械臂关节超出 ±π）重新计算，得到 2438 条 demo_clean（见 README 3.1，HF `AAyano/RoboTwin2.0-aloha-agilex-clean50-processed`）。

## 3. 为了 JAX / pi0.5 做的改动

| 项目 | LiLa（PyTorch） | pi0.5（JAX） | 原因 |
|---|---|---|---|
| anchor 数 | 每个样本以概率 0.125 成为 anchor（batch 128 期望约 16 个） | 每 batch **恰好** max(round(B/8), 8) 个（B=32 → 8 个） | jit 需要静态形状。跨 episode 负样本取自同 batch 其他 anchor 的正样本路径，B=32 时按 1/8 只有 4 个 anchor，每个只剩 3 条跨 episode 负样本，与 V7.12 的 1+1+4 不符；下限 8 保证每个 anchor 都有 4 条（训练日志 `worldlens_cross_count` 应为 4.0）。代价：anchor 比例变为 1/4，DINOv3 每步编码 272 帧，整步计算约多 5% |
| 路径长度 | 按 L 变长 | 一律补零到 17 帧（max_scale + 1） | 静态形状。补零的增量为 0，log-signature 一阶（求和）和二阶（每项都含增量因子）都不变，**补零是精确的** |
| 跨 episode 候选 | batch 内其他正样本 | 同上，在 host 上采样后作为索引传入 | 一样的规则，只是采样放在数据侧 |
| WorldLens 模块学习率 | 与主模型相同（2e-4） | pi0.5 学习率 × 4（峰值 1e-4） | pi0.5 微调学习率只有 2.5e-5，WorldLens 模块从零开始训练，用 2.5e-5 太慢。可用 `--worldlens-lr-scale` 修改 |
| DINOv3 | HF transformers | 纯 JAX 重写（`jax_dinov3.py`） | 放进同一个 jit；不需要在 JAX 进程里装 torch 版 DINO |
| 总损失 | flow + 0.5·future + λ·WorldLens | flow + λ·WorldLens | pi0.5 没有 future-feature 头 |

基于 RoboTwin `policy/pi05` 的 `pi05_aloha_full_base` 调整后的唯一训练配方：pi05_base 初始化、Full SFT、
global batch 32、30k 步、EMA 0.99、AdamW（b2=0.95，梯度裁剪 1.0）、cosine 学习率（1k warmup，峰值 2.5e-5，衰减到 2.5e-6，
decay_steps 30k）、`adapt_to_pi=False`、delta 关节动作、quantile 归一化、prompt = episode 的指令。
默认双卡 `FSDP_DEVICES=2`（单卡启动时为 1）；按硬件调整分片数，不改变训练超参数。

数据读取：RoboTwin HDF5 直接读（不转 LeRobot）。state = `joint_action/vector[t]`，
actions = `joint_action/vector[t+1 : t+51]`（越界时重复最后一帧），三个相机 head→cam_high、left→cam_left_wrist、
right→cam_right_wrist，prompt 为该 episode 随机一条 "seen" 指令。与 RoboTwin 官方 `process_data_pi05` 的约定一致。

## 4. 验证记录

| 日期 | 检查 | 结果 |
|---|---|---|
| 2026-11-10 | PyTorch 版 DINOv3 vs HF transformers | fp32 完全一致（max diff 0）；bf16 误差与 HF 自己的 bf16 相当 |
| 2026-11-11 | JAX DINOv3 vs PyTorch 参考（fp32，无 TF32） | fp32：mean diff 6.7e-3，min cos 0.999997；bf16：mean diff 0.150（torch 自己的 bf16 是 0.168） |
| 2026-11-11 | JAX WorldLens loss vs PyTorch 移植（后者已与 LiLa 代码逐项对过） | 每个尺度都一致，world signature 相对误差 1.9e-6（含补零） |
| 2026-11-12/13 | pi0.5 LoRA baseline 30k 步完整训练（旧仓库） | 正常收敛，loss 0.1285 → 0.0013 |
| 2026-12-06 | 历史 LoRA 配方（现已移除）真实数据 4 步（batch 8，2 anchor，1 张 RTX 6000 Ada） | flow loss 与 WorldLens loss 都正常，WorldLens 梯度非零，λ 按预热增长；约 4.7 s/step |
| 2026-12-06 | 训练 3 步 → 保存 → `serve_policy` 加载 WorldLens checkpoint → `scripts/check_serve_roundtrip.py` 发送真实 RoboTwin 观测 | 加载、推理正常，返回 (50, 14) 动作 chunk |
| 2026-12-07 | 每 batch 8 个 anchor（B=32）：真实数据管线连续 10 个 batch（5 个尺度各 2 次） | 80 个 anchor 全部拿到 4 条跨 episode 负样本，`worldlens_cross_count`=4.00，loss 正常 |

2026-12-06 冒烟测试时修掉了三个（旧 pi05_LAVA 仓库里同样存在、但从未触发过的）bug：

1. **权重合并**：Q-Former 的层放在 Python list 里，参数路径含整数键，openpi 的 `_merge_params`（`"/".join`）会报
   `TypeError`。改为在 tuple 路径上合并（`pi0_worldlens._merge_params`），语义不变。
2. **graphdef 不一致**：线性层的初始化函数每次建模型都是新闭包，nnx 把它存在 graphdef 里，导致
   `jax.eval_shape(init)` 与真实 init 的 graphdef 比较不相等、jit 报 pytree 结构错误。改为模块级、按 fan_in 缓存的
   初始化函数，初始化分布完全不变。
3. **checkpoint 恢复失败**：同样因为 Q-Former 的层放在 list 里，Orbax 保存再读回后整数键变成字符串（`'0'`），
   `serve_policy` 加载时 pytree 结构不一致。改为具名属性 `layer_0`、`layer_1`，参数路径里不再有整数键。

**还没验证的**：当前 Full SFT 配方（global batch 32、30k 步，多卡、FSDP）下的 WorldLens 完整训练（上述 LoRA 结果为历史验证）。
第一次在新集群上跑时先用 `SMOKE=true`。
