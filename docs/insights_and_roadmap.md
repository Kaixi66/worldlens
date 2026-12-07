# WorldLens：验证过的想法、结论与路线图

更新：2026-12-06。数字全部来自 [v7_series_summary_2026-10-03.md](v7_series_summary_2026-10-03.md)（RoboTwin 10 任务，
demo_clean，每任务 50 次，eval seed 0，L40S 评测，Stage 1 epoch 12），除非特别注明。

---

## 1. WorldLens 是什么

一个只在训练时使用的辅助对比损失，加在 VLA 的 action expert 上：给定策略对一段动作的内部表示，让它从若干条
"世界变化路径"里认出真正对应的那一条。推理时完全不用它，不增加任何推理开销。

```
世界侧   帧 t..t+L（头部相机）──冻结 DINOv3 第 -4 层──► Q-Former（8 query × 16 维）──► 状态 Y_t（128 维）
                                                                      │ 帧间差分 Y_{t+1}-Y_t
                                                                      ▼
                                                    + 1/L 时间通道 → depth-2 log-signature → graded_soft 归一化
                                                                      │
动作侧   action expert 最后一层隐状态 h_{t+1..t+L} ──MLP──► 128 维增量 ─┘（同样的 signature 编码）

打分 -‖a - w‖²，InfoNCE（τ=0.07）。候选 = [正样本, 1 条同 episode 路径（距离 ≥ 2L）, ≤ 4 条其他 episode 的路径]
L ∈ {1, 2, 4, 8, 16}，每个 batch 统一一个 L；约 1/8 的样本做 anchor（按任务、episode 均衡）；λ = 0.01（前 5% 步数线性预热）
```

总损失：`L = L_flow + 0.5·L_future + λ·L_WorldLens`（LiLa）/ `L = L_flow + λ·L_WorldLens`（pi0.5）。

## 2. 版本谱系（V6.4 之后）

```
V6.4  FiLM 开，4 同 episode + 4 跨 episode                                   71.6（4 次评测平均）
 ├─ V7     FiLM 关，没有同 episode，batch 内约 15 条同尺度路径全当负样本          63.8
 ├─ V7.1   FiLM 关，8 个 episode 各采 2 个正样本，互为同 episode 负样本             70.4
 └─ V7.11  = V6.4，同 episode 4 → 1                                             73.0
     └─ V7.12  = V7.11 + 关 FiLM + 复用 world 编码       ← 当前默认              73.2（baseline 68.6）
         ├─ V7.13  同 episode 改近距离难例 + 动作过滤                              67.6
         ├─ V7.14  + 延长路径 [t, t+2L]                                          69.8（H200 训练）
         ├─ V7.15  + 前缀路径 [t, t+L/2]                                         70.4（H200 训练）
         ├─ V7.16  延长 + 前缀                                                   70.6
         ├─ V7.17  同 episode = 0                                                未汇总
         ├─ V7.18  λ = 0.017                                                    未汇总
         ├─ V7.19  去掉 S1，尺度 {2, 4, 8, 16}                                    未汇总
         └─ V7.20  λ = 0.005                                                    未汇总
```

V7.17–V7.20 的配置都在 `lila/configs/robotwin_worldlens_v71{7,8,9}.yaml` / `v720.yaml`（与 V7.12 只差一个字段）。
它们的评测结果在旧集群 `runs/LAVA/robotwin/eval/` 下，**还没有汇总进本文档**，拿到后请补到第 5 节。

## 3. 验证过的想法

### 3.1 负样本怎么选（V7 系列的主线）

| 想法 | 实验 | 结果 | 结论 |
|---|---|---|---|
| 需要同 episode 负样本吗 | V7（无，batch 内约 15 条）vs V7.12（1 同 + 4 跨） | 63.8 → 73.2 | 负样本结构影响很大；但 V7 同时改了负样本数量（15 vs 4），还分不清是哪个因素（V7.17 用来回答） |
| 同 episode 要几条 | V6.4（4 条）vs V7.11（1 条） | 71.6 → 73.0 | 1 条就够 |
| 同 episode 越难越好吗 | V7.13 近距离难例 | 73.2 → 67.6 | 不是。近距离片段在 S1/S2 大多是动作相同的假负样本（S1 58%），训练后也学不会。有用的是**均匀采样、偏远距离**的那一条 |
| FiLM 有没有用 | V7.11（开）vs V7.12（关） | 73.0 ≈ 73.2 | 对成功率无影响，只让跨 episode 负样本变得过于容易（acc 0.97 vs 0.81），还慢 25%，关掉 |
| 学片段内顺序 | 半段交换 probe；历史上用 order negative 训练的版本 | 所有当前模型都在随机水平；V5.1–V6.2（用 order negative）67.4–71.4，不用的 V6.3–V7.12 69.8–73.2 | graded_soft 下二阶只占约 1.5% 能量，学不到；学到了（V6.2）也不涨成功率。放弃 |
| 学时长（同起点、不同长度） | V7.14 只加延长 / V7.15 只加前缀 / V7.16 两种都加 | 单侧只会产生单方向偏好；V7.16 基本学会了时长（延长 0.50 → 0.69），但成功率 70.6 < 73.2 | 时长确实是盲区、也学得会，但学会了不涨成功率，反而造成任务交换（open_microwave +22，stamp_seal −24，turn_switch −18，配对检验都显著） |

### 3.2 表征本身（V6.1–V6.4 定下来的底座）

- `state_delta`（Q-Former 状态的帧间差分）+ 1/L time channel + graded_soft 归一化 + 负 L2 打分。
- action tap 用最后一层（final-normed，进入 action head 之前）；第 6 层（70.2）、第 8 层（V6.5：70.8–73.2）都没有明显更好。
- 小尺度 S1/S2 loss 最高、梯度最大，但假负样本也最多 → 是否该去掉 S1 是 V7.19 的问题。

### 3.3 V7.12 到底带来了什么

- 比无 WorldLens 的 LiLa-WAM baseline 高 4.6 点（10 任务 68.6 → 73.2）；去掉两个一直 100% 的任务后 8 任务平均高 5.75。
- 提升集中在 open_microwave（+24）、stamp_seal（+20）、move_stapler_pad（+10）：最长的任务和需要精确定位/接触的任务。
- V7.11 的提升落在同样几个任务上（micro +18、stamp +22），所以不像是噪声。

## 4. 方法论上的结论（以后做实验都适用）

1. **训练日志里的指标预测不了成功率。** 19 个 Stage 1 run：梯度比 r = +0.19，candidate acc r = +0.28，
   WorldLens loss r = −0.28。判断设计只能看 eval 或针对性 probe。
2. **"模型分不开"≠"值得训练"。** 近距离难例、片段顺序、时长都是反例。加新负样本前，先用 probe 确认现有模型
   在它上面确实分不开；训练后用**同一口径**的 probe 确认学会了。
3. **表征变好 ≠ 成功率变好**（V7.16）。
4. **看逐任务、逐场景，不要只看平均。** V7.16 平均只差 2.6 点，背后是三个任务各 ±20 点。按场景 seed 配对做符号检验
   比平均值敏感得多。
5. **硬件本身就有差异。** 不同训练 GPU 约 5 点，换评测 GPU 0–2 点，换 eval seed 约 ±1 点，单任务（50 次）约 ±7 点。
   **只在同一训练 GPU、同一评测 GPU 上比较版本；1–2 点的差距不能当真。**
6. **报 8 任务平均**（10 任务时）。50 任务时同样要单独看一直饱和的任务。

## 5. V7.16 之后原本的计划（2026-10-03）

| 优先级 | 实验 | 要回答的问题 | 状态 |
|---|---|---|---|
| 1 | **V7.17**：V7.12，同 episode = 0 | V7 掉分是缺同 episode，还是负样本结构（15 vs 4） | 已在旧集群提交，结果待汇总 |
| 2 | **V7.18**：V7.12，λ = 0.017 | V7.16 的任务交换是否来自 WorldLens 梯度压力变大（梯度比 0.45 → 0.77） | 已提交，结果待汇总 |
| 3 | **V7.19**：去掉 S1，尺度 {2, 4, 8, 16} | S1 的噪声梯度是否在拖累 | 配置已有，结果待汇总 |
| — | **V7.20**：λ = 0.005 | 和 V7.18 相反方向，看 λ 往小调的影响 | 配置已有，结果待汇总 |
| 4 | 新负样本 probe：同任务同阶段、小幅时间平移 | 还有没有值得训练的新盲区 | 计划中 |
| 5 | 对称 InfoNCE：以 world 为 anchor，在 action 里找 | 给 action 一侧加负样本有没有帮助 | 需改代码（小） |
| 6 | V7.12 在 H200 上训练 | 给 V7.14 / V7.15（H200）补同硬件对照 | 只改配置 |
| 7 | 尺度按任务时长归一化 | 让同一个 L 在不同任务里对应相近的阶段跨度（S16 在 grab_roller 约占 1/6 个 episode，在 open_microwave 只占约 2%） | 需改代码 |

**不建议继续的方向**：近距离同 episode 难例（V7.13 已否定）、反转顺序（太容易）、片段内顺序/半段交换
（学不会，历史成功率也不支持）、继续细调跨尺度负样本（V7.16 已说明时长表征不直接带来成功率）。

## 6. 现在的计划（2026-12，本仓库）

### 6.1 已完成

- LAVA 改名为 **WorldLens**，代码、配置、指标全部改名（旧的 LAVA checkpoint 不再使用，不做兼容）。
- 两个 backbone 统一到一个仓库：`lila/`（LiLa-WAM，PyTorch）和 `pi05/`（openpi pi0.5，JAX），默认都是 V7.12。
- 扩到 RoboTwin 2.0 全部 50 个任务：
  - LiLa：50 任务联合训练，clean + randomized 两种数据都用：每任务 50 clean + 200 randomized（与 10 任务实验同一套选取规则）。
  - pi0.5：50 任务联合训练，**只用 demo_clean，不用 randomized**（每任务 50 条，即 RoboTwin 排行榜的训练数据），训练配方基于 RoboTwin 官方
    `pi05_aloha_full_base` 调整为唯一 Full SFT 配方（global batch 32，30k 步）。
- pi0.5 移植细节和验证见 [pi05_port.md](pi05_port.md)。

### 6.2 接下来要跑的实验（按顺序）

| # | backbone | 实验 | 命令 | 目的 |
|---|---|---|---|---|
| 1 | LiLa | baseline vs V7.12（50 任务） | `scripts/robotwin/lila/train/train.sh`（`MODE=baseline/worldlens`） | 10 任务上的 +4.6 在 50 任务上是否成立 |
| 2 | pi0.5 | baseline vs V7.12（全量） | `scripts/robotwin/pi05/train/train.sh`（`MODE=baseline/worldlens`） | WorldLens 能否迁移到另一个 backbone；baseline 对照排行榜 pi0.5 的 70.66（clean） |
| 3 | 两者 | 补齐 V7.17–V7.20 的 10 任务结果并写进第 5 节 | — | 决定 50 任务上要不要换默认版本 |
| 4 | 两者 | 第 5 节里 4–7 的实验 | — | — |

比较规则：同一对 baseline / WorldLens 必须用同一种 GPU 训练、同一种 GPU 评测；每任务 100 次（50 任务时）；
报告逐任务结果，并对差异大的任务做按场景 seed 的配对检验。

### 6.3 已有的参考数字

- RoboTwin 排行榜 pi0.5（50 任务联合训练、只用 clean 数据；评测 clean / randomized 两种场景）：70.66 / 46.0。官方没有公布它用的是全量还是 LoRA 配方。
- 本仓库之前在另一台机器（RTX 6000 Ada）上跑过 pi0.5 **LoRA** baseline（30k 步），只评完 6 个任务就因为评测进程
  依赖 X 转发而中断：adjust_bottle 91、beat_block_hammer 74、click_alarmclock 53、blocks_ranking_rgb 52、
  blocks_ranking_size 49、handover_block 30（每任务 100 次）。这只是 LoRA 配方的部分结果，不能当成默认（全量）配方的 baseline。
