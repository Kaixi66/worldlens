> **命名说明**：WorldLens 之前叫 LAVA。本文是 2026-10-03 的原始总结，方法名、配置名、指标名已统一改为
> WorldLens（例如 `configs/robotwin_lava_v712.yaml` → `lila/configs/robotwin_worldlens_v712.yaml`，
> `Loss_LAVA` → `Loss_WorldLens`）；**历史路径保持原名**（如 `runs/LAVA/...`，相对于旧项目根目录），因为那些文件实际就在那里；
> 集群运维相关的段落已删除。数字没有任何改动。后续的分析与计划见
> [insights_and_roadmap.md](insights_and_roadmap.md)。
>
> 文中引用的各版本配置文件（`robotwin_worldlens_v*.yaml`）和对应的代码路径已从仓库删除，当前代码只实现 V7.12；
> 需要时可在 git 历史中找到（commit `c0afc9a` 及之前）。

# WorldLens V7 系列：监控、评测结果与设计结论

更新时间：2026-10-03 18:00（美东时间）；首版 2026-10-02 22:00
覆盖范围：V6.4 → V7.18 的训练、RoboTwin 10-task eval、全部离线 probe，以及对历史版本（V1–V6.6、无 WorldLens baseline）的重新汇总。
前一份分析：[worldlens_v6_to_v63_training_eval_analysis_2026-09-14.md](worldlens_v6_to_v63_training_eval_analysis_2026-09-14.md)（V6–V6.3）。

本文所有数字都从原始文件重新提取：eval 的 `summary.txt`、训练日志 CSV、probe 的 `summary.json`。除特别说明外，SR 都是 `demo_clean`、每任务 50 次、eval seed 0、在 L40S 上评测。

---

## 0. 摘要

1. **目前最好的版本是 V7.12（73.2%），比同条件的无 WorldLens baseline（68.6%）高 4.6 个点。** 提升集中在 open_microwave（+24）、stamp_seal（+20）、move_stapler_pad（+10）；V7.11（73.0%）的提升模式相同。
2. **V7.12 是当前的底座**：V6.4 的表征，关闭 FiLM，复用 world 编码，每个 anchor 1 条 same-episode + 4 条 cross-episode negative。和 V7.11 效果持平，训练快约 25%。
3. **训练日志里的指标都不能预测 SR**（19 个 stage1 run：梯度比 r = +0.19，candidate acc r = +0.28，WorldLens loss r = −0.28）。判断设计好坏只能看 eval，或者看有针对性的 probe。
4. **"模型分不开的 negative" 不等于 "值得训练的 negative"**。近距离 same-episode（V7.13）训练后学不会，SR 还降了 5.6 个点；片段内顺序（半段交换）所有当前模型都在随机水平，历史上用 order negative 训练也没有提升 SR。
5. **找到一个明确的盲区：时长。** 同起点、只改时长的路径里，V7.12 对延长 [t, t+2L] 只有 0.50（随机），S2/S4 约 0.35。
6. **只从一侧加跨尺度 negative，只会产生单方向偏好。** 只训延长（V7.14）：延长 0.50 → 0.77，前缀 0.77 → 0.58；只训前缀（V7.15）：前缀 0.77 → 0.79，延长 0.50 → 0.39。历史上混合尺度训练的 V2 也没学会时长，V4 有强烈的单向偏好。V7.16（两边同时加）在表征上基本消除了偏好（延长 0.50 → 0.69，前缀 0.77 → 0.72）。
7. **但学会时长没有转化为 SR：V7.16 为 70.6%，比 V7.12 低 2.6 个点。** 它造成了明显的任务交换：open_microwave +22，stamp_seal −24，turn_switch −18；按场景 seed 配对检验都显著，并且在另一张 GPU 上训练的 V7.14 上能复现。按任务拆分的 probe 显示时长表征在各任务上的提升很均匀，**和每个任务的 SR 变化无关**。目前最可能的解释是：WorldLens 对策略的梯度压力增加了约 60%（梯度比 0.45 → 0.77），扰动了共享表征。V7.18（只提高 λ）正在检验这个解释。
8. **小尺度 S1/S2 的 loss 最高、梯度最大，但信息量最低**（false negative 比例高），去掉 S1 是值得一试的下一个实验。
9. **硬件会影响结果**：同一配置在不同训练 GPU 上（都在 L40S 上评测）可以差约 5 个点；同一 checkpoint 换 eval GPU 差约 2 个点。版本比较必须在同一训练 GPU、同一 eval GPU 上做。

---

## 1. 当时的任务状态

（任务队列与集群运维相关的内容已从公开版本中删除。）

---

## 2. 版本定义

所有 V7.x 都基于 V6.4 的表征：`state_delta`（冻结的 DINO ViT-L 第 −4 层特征 → world Q-Former 8 queries × 16 维 → 帧间差分），depth-2 LogSignature，1/L time channel，`graded_soft` 归一化（ρ = 1），负平方 L2 打分，温度 0.07，λ = 0.01（前 5% 步数预热），action tap = 最后一层，12 epoch，seed 42，batch 128，WorldLens anchor 比例 0.125，`batch_uniform` 尺度采样（每个 batch 一个尺度 L ∈ {1, 2, 4, 8, 16}）。

```
V6.4  FiLM 开，episode_balanced：4 same-episode（≥2L 均匀）+ 4 cross-episode
 ├─ V7      FiLM 关，batch：整个 batch 的同尺度路径都作为 negative（约 15 个），无 same-episode
 ├─ V7.1    FiLM 关，paired_batch：8 个 episode 各采 2 个正样本，互为 same-episode negative（改变了 base batch 构成）
 └─ V7.11   = V6.4，same-episode 从 4 条改为 1 条
     └─ V7.12   = V7.11，关 FiLM + 复用 world 编码              ← 当前底座
         ├─ V7.13   same-episode 改为近距离优先 + 动作过滤
         ├─ V7.14   + 延长路径 [t, t+2L]（动作过滤）
         ├─ V7.15   + 前缀路径 [t, t+L/2]（动作过滤）
         └─ V7.16   + 延长 + 前缀
```

| 版本 | 与父版本的唯一差别 | Config |
|---|---|---|
| V7.11 | `worldlens_num_same_episode_negatives: 4 → 1` | `configs/robotwin_worldlens_v711.yaml` |
| V7.12 | `world_condition.enabled: false`，`worldlens_reuse_world_signatures: true` | `robotwin_worldlens_v712.yaml`（和 V7 的 config 只差 negative 设置） |
| V7.13 | `worldlens_same_episode_sampling: near_filtered`，`worldlens_same_episode_action_min_rel: 0.25` | `robotwin_worldlens_v713.yaml` |
| V7.14 | `worldlens_cross_scale_negatives: [extend]`，`worldlens_cross_scale_min_motion: 0.25` | `robotwin_worldlens_v714.yaml` |
| V7.15 | `worldlens_cross_scale_negatives: [prefix]` | `robotwin_worldlens_v715.yaml` |
| V7.16 | `worldlens_cross_scale_negatives: [extend, prefix]` | `robotwin_worldlens_v716.yaml` |

**各个机制的具体做法：**

- **复用 world 编码**（V7.12 起）：没有 FiLM 时，候选的 world signature 与 anchor 无关。所以 same-episode 路径一次性批量编码，cross 候选直接复用正样本已算好的 signature。单元测试确认 logits、loss 和全部梯度与逐 anchor 重编码一致（只有浮点求和顺序带来的约 1e-6 差异）。world Q-Former 的调用次数从 1 + 2N 降到 2。
- **近距离 + 过滤**（V7.13）：先在 [2L, 4L) 里找，没有再依次退到 [4L, 8L)、≥8L；只接受 `action_rel ≥ 0.25` 的片段，`action_rel = ‖Δa_pos − Δa_neg‖ / (‖Δa_pos‖ + ‖Δa_neg‖)`，在关节动作增量上计算。
- **跨尺度 negative**（V7.14 起）：起点和正样本相同、时长不同的 world 路径，按它自己的尺度计算 signature（time channel 为 1/L′）。
  - 延长：只多读 L 帧，正样本的 DINO 帧直接复用；要求 t+2L 不超出 episode 末尾。
  - 前缀：直接截取正样本已编码的前 L/2 个增量，不读新帧；要求 L ≥ 2。
  - 过滤：不重叠的那段（延长的 [t+L, t+2L]，前缀的 [t+L/2, t+L]）的关节动作路径长度必须 ≥ 0.25 × 重叠部分，并且大于 1e-3，否则视为静止，不使用。

---

## 3. Eval 结果

### 3.1 主线对比（H100 NVL 训练，stage1 e12，L40S 评测）

| 版本 | 平均 | adjust | grab | hang | move | micro | press | scan | stack | stamp | turn |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Baseline（无 WorldLens）** | **68.6** | 100 | 100 | 58 | 32 | 24 | 94 | 80 | 88 | 42 | 68 |
| V6.4（eval seed 0 / 1 / 2） | 72.2 / 71.8 / 70.8 | 100 | 100 | 62 / 60 / 50 | 42 / 34 / 30 | 58 / 64 / 48 | 90 / 92 / 86 | 80 / 68 / 86 | 66 / 84 / 86 | 56 / 52 / 48 | 68 / 64 / 74 |
| V7 | 63.8 | 100 | 100 | 26 | 32 | 60 | 98 | 80 | 56 | 30 | 56 |
| V7.1 | 70.4 | 100 | 100 | 28 | 48 | 56 | 98 | 80 | 76 | 52 | 66 |
| V7.11 | 73.0 | 100 | 100 | 64 | 32 | 42 | 92 | 84 | 84 | 64 | 68 |
| **V7.12** | **73.2** | 100 | 100 | 56 | 42 | 48 | 94 | 78 | 82 | 62 | 70 |
| V7.13 | 67.6 | 100 | 100 | 46 | 36 | 42 | 98 | 70 | 74 | 52 | 58 |
| V7.16 | 70.6 | 100 | 100 | 48 | 40 | **70** | 96 | 82 | 80 | **38** | **52** |

V6.4 还有一次 RTX 6000 BW 上的 eval（seed 3）：71.4。4 次 eval 的均值为 71.55。

**其他硬件上的 V7.x：**

| 版本 | 训练 GPU | 平均 | adjust | grab | hang | move | micro | press | scan | stack | stamp | turn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| V7.15 | H200 | 70.4 | 100 | 100 | 54 | 34 | 44 | 94 | 84 | 82 | 48 | 64 |
| V7.14 | H200 | 69.8 | 100 | 100 | 36 | 36 | **70** | 96 | 82 | 70 | **46** | 62 |

V7.15（H200）**不能直接和 V7.12（NVL）比**：训练 GPU 不同（见 3.3）。V7.12 在 H200 上的同硬件对照还没有跑。

### 3.2 Baseline 对比 V7.12

| 任务 | Baseline | V7.12 | 差值 |
|---|---|---|---|
| open_microwave | 24 | 48 | **+24** |
| stamp_seal | 42 | 62 | **+20** |
| move_stapler_pad | 32 | 42 | **+10** |
| turn_switch | 68 | 70 | +2 |
| press_stapler | 94 | 94 | 0 |
| hanging_mug | 58 | 56 | −2 |
| scan_object | 80 | 78 | −2 |
| stack_blocks_two | 88 | 82 | −6 |
| adjust_bottle / grab_roller | 100 / 100 | 100 / 100 | 饱和 |
| **10 任务平均** | **68.6** | **73.2** | **+4.6** |
| **去掉 2 个饱和任务后（8 任务平均）** | 60.75 | 66.5 | **+5.75** |

- 单任务 50 次，二项分布的标准误在 50% 附近约 ±7 个点。所以 ±2 到 6 个点的变化都在噪声范围内；+10 到 +24 的变化，再加上 V7.11 有同样的模式（micro +18、stamp +22），比较可信。
- 提升最大的三个任务里，open_microwave 是最长的任务（平均 748 帧），stamp_seal 和 move_stapler_pad 都需要精确定位或接触。这只是观察，还没有验证机制。

### 3.3 硬件和评测本身的波动（修正之前的说法）

同一配置、同一 seed 的无 WorldLens baseline（stage1 + stage2 流程，stage2 e4）：

| 训练 GPU | Eval GPU | SR |
|---|---|---|
| H100 NVL | L40S | 75.4 |
| H100 NVL（同一 checkpoint） | RTX A6000 | 73.6 |
| A6000 | RTX A6000 | 73.6 |
| A100 | L40S | 72.6 |
| A100（同一 checkpoint） | RTX 6000 Ada | 72.6 |
| RTX 6000 BW | RTX 6000 BW | 70.6 |
| L40S | L40S | 70.2 |
| RTX 6000 Ada | RTX 6000 Ada | 63.8 |

- **之前说"同配置在不同 GPU 上 63.8–75.4"不准确**，那个范围同时混了训练 GPU 和 eval GPU 两个因素。
- **只看在 L40S 上评测的**：不同训练 GPU 在 70.2–75.4 之间，差约 5 个点。
- **同一个 checkpoint 换 eval GPU**：差 0 到 1.8 个点。
- V6.5 配置相同、不同训练 GPU（都在 L40S 上评测）：A100 73.8，H100 NVL 71.0 / 73.2 / 70.8（3 个 eval seed）。
- 同一个 checkpoint 只换 eval seed：V6.4 为 70.8–72.2，V6.5 为 70.8–73.2，V6.6 为 70.8–72.2，也就是约 ±1 个点。
- 用户的看法：在同一台设备上训练，结果波动很小。**结论：不同版本只在同一训练 GPU、同一 eval GPU 上比较；1–2 个点的差距仍要谨慎对待。**

### 3.4 早期版本（stage1 e12，L40S 评测）

| 版本 | 平均 | 备注 |
|---|---|---|
| V1 | 58.8 | λ = 0.1，混合尺度，全 batch 候选 |
| V2 | 71.0 | 混合尺度，全 batch 候选（**包含不同尺度、同任务**），order 打乱 |
| layer6 | 70.2 | action tap = 第 6 层 |
| V3 | 68.8 | episode_local（local + order），不用 batch 候选 |
| V4 final | 70.6 | 同尺度跨任务 family + local/far + order，EMA 校准 |
| V4 λ=0.003 | 61.0 | |
| V5 | 71.2 | batch_uniform 开始，动作相似度降权 |
| V5（Q-Former LR × 0.25） | 67.6 | |
| V5.1 | 67.4 | |
| V5.2 / batchmean | 69.4 / 69.4 | |
| V6 | 68.0 | state_delta + 8 queries，S1/S2 梯度爆炸 |
| V6.1 | 71.4 | + time channel |
| V6.2 | 68.4 | + FiLM |
| V6.3 | 69.8 | graded_soft + neg-L2 + episode_balanced，无 time |
| V6.5（tap 8） | 71.0 / 73.2 / 70.8（A100 训练：73.8） | |
| V6.6（projected 3rd） | 71.2 / 72.2 / 70.8 | |

完整的 48 次 eval（包括 stage2、continuous、各硬件 baseline）见附录 A。

---

## 4. 训练指标汇总（训练末期 10% 步数的均值）

| 版本 | 训练时长 | s/step | Loss_WorldLens | Cand acc | Same-ep acc | Cross-ep acc | 延长 acc | 前缀 acc | WorldLens/策略梯度比 |
|---|---|---|---|---|---|---|---|---|---|
| V6.4 | 24:48 | 1.64 | 0.369 | 0.841 | – | – | – | – | 0.379 |
| V7 | 9:54 | 0.65 | 0.861 | 0.746（retrieval） | – | – | – | – | 0.492 |
| V7.1 | 10:06 | 0.66 | 0.505 | 0.804 | – | – | – | – | 0.358 |
| V7.11 | 16:20 | 1.09 | 0.177 | 0.914 | 0.933 | 0.974 | – | – | 0.197 |
| V7.12 | 12:34 | 0.82 | 0.565 | 0.781 | 0.903 | 0.814 | – | – | 0.454 |
| V7.13 | 12:37 | 0.83 | 0.656 | 0.728 | 0.833 | 0.795 | – | – | 0.431 |
| V7.14（H200） | 13:17 | 0.86 | 0.788 | 0.689 | 0.893 | 0.782 | 0.814 | – | 0.732 |
| V7.15（H200） | 11:38 | 0.78 | 0.672 | 0.740 | 0.901 | 0.808 | – | 0.877 | 0.581 |
| V7.16 | 14:12 | 0.94 | 0.976 | 0.594 | 0.895 | 0.787 | 0.747 | 0.780 | 0.766 |

- 所有版本的策略 loss 都一样：Loss_Flow 约 0.0017，Loss_Future 约 0.124。WorldLens 没有影响策略本身的拟合。
- GPU 显存峰值都在 17–18 GB 左右（H100 NVL 有 94 GB）。
- 训练日志里的跨尺度准确率**只统计通过了动作过滤的 anchor**，比 probe 的统一口径偏高（见 5.5）。
- V7.14 / V7.15 的过滤情况：延长可用 65.7%（静止 25.6%，超出 episode 8.6%）；前缀可用 55.3%（静止 24.7%，S1 无法取前缀 20%）。
- V7.11 的分类指标：同任务 cross acc 0.986，跨任务 cross acc 0.978（同任务 cross 并不更难），cross 候选里同任务只占 10%；same-episode 占 negative 竞争的 75%（随机水平 0.2）。
- V7.12 的同一组指标：same-episode 占比 0.252，hardest-is-same 0.196，基本在随机水平。
- V7.13 的采样：近距离 89%、中 7.5%、远 3.4%；检查过的候选中 34% 因动作相同被拒；平均距离 6.2L（V7.12 为 31L）；近距离准确率从 0.71 升到 0.82；S1 只到 0.67。

### 4.1 V7.12 各尺度（训练末期）

| 尺度 | WorldLens loss | Candidate acc | Same-ep acc | WorldLens 分支梯度 |
|---|---|---|---|---|
| S1 | 1.050 | 0.608 | 0.812 | **0.079** |
| S2 | 0.775 | 0.696 | 0.864 | 0.072 |
| S4 | 0.559 | 0.773 | 0.908 | 0.062 |
| S8 | 0.304 | 0.879 | 0.954 | 0.046 |
| S16 | 0.135 | 0.950 | 0.978 | 0.029 |

只有 39% 的正样本路径落在被执行的前 16 步动作里（`WorldLens_Executed_Path_Ratio` = 0.393），其余落在 chunk 后半段。

---

## 5. 离线 probe（固定 checkpoint，不更新参数）

所有 probe 都是：每个 checkpoint 看到完全相同的 batch、候选和随机数，每个变体放进 [正样本, 变体, 4 条 cross] 的 6 选 1 里比较。**随机水平为 0.2**（变体比 4 条 cross 都难的概率）。主要指标：

- **acc**：正样本得分高于该变体的比例；
- **hardest**：该变体得分高于所有 4 条 cross 的比例。

### 5.1 P1：same-episode（均匀 ≥2L）对没训练过的模型难不难？
`runs/LAVA/analysis/hard_negative_probe_20260928/`，每个模型 3059 个 anchor，平均距离 30.7L。

| 模型 | 训练时有无 same-ep | Hard mass | Hardest | Hard acc | Cand acc |
|---|---|---|---|---|---|
| V7 e2 | 无 | 0.250 | 0.233 | 0.836 | 0.671 |
| V7 e12 | 无 | 0.273 | 0.222 | 0.908 | 0.812 |
| V7.1 e2 | 1（paired） | 0.216 | 0.206 | 0.844 | 0.650 |
| V6.4 e2 | 4（FiLM） | 0.496 | 0.406 | 0.904 | 0.849 |
| V6.4 e12 | 4（FiLM） | 0.638 | 0.418 | 0.950 | 0.925 |

- 均匀 ≥2L 的 same-episode negative 对 V7 来说和随机 cross 一样难。**V7 不存在 "same-episode 盲区"。**
- V6.4 的 hard mass 高，是因为 cross 太容易（FiLM），不是因为它分不开 same-episode。**hard mass 是相对量，必须和 acc 一起看。**

### 5.2 P2：same-episode 按距离分档
`runs/LAVA/analysis/same_episode_distance_probe_20260929/`。"动作相同"：`action_rel < 0.25`。

| 模型 | 近 [2L,4L) acc（动作不同） | 中 [4L,8L) | 远 ≥8L | 近距离 hardest（全部） |
|---|---|---|---|---|
| V7（无 same-ep） | 0.792 | 0.847 | 0.928 | 0.456 |
| V7.1 | 0.813 | 0.867 | 0.929 | 0.408 |
| V7.11（1 条，FiLM） | 0.805 | 0.856 | 0.959 | 0.794 |
| V6.4（4 条，FiLM） | 0.841 | 0.886 | 0.973 | 0.718 |

"动作相同"的比例（V7 的 anchor，近 / 中 / 远）：S1 58% / 39% / 14%，S2 35% / 20% / 11%，S4 15% / 7% / 6%，S8 3% / 3% / 2%，S16 2% / 0% / 1%。

- 近距离确实更难（V7 的 hardest 0.46，随机为 0.2）；但 S1/S2 的近距离片段大多是 false negative，对它们所有模型的 acc 都只有约 0.6。
- 用均匀 same-episode 训练主要提升**远距离**（0.93 → 0.96–0.97），近距离几乎不变。

### 5.3 P3：反转顺序与半段交换
`runs/LAVA/analysis/reversed_order_probe_20260930/`，重建自检误差 3e-6。

| 模型 | 反转 acc（动作不同） | 反转 hardest | 半段交换 acc（动作不同） | 半段交换 margin |
|---|---|---|---|---|
| V7.12 | 0.925 | 0.154 | **0.477** | 0.001 |
| V7 | 0.920 | 0.160 | 0.539 | 0.002 |
| V7.11 | 0.881 | 0.623 | 0.514 | 0.001 |
| V6.4 | 0.891 | 0.535 | 0.522 | 0.001 |
| V6.2（用 order negative 训练过） | 0.884 | 0.536 | **0.786** | 0.111 |

- **反转很容易**：一阶净位移变号，模型对它比对随机 cross 还容易分开。19% 的反转片段动作不变（静止或来回），是 false negative。
- **半段交换（净位移不变，只改顺序）所有当前模型都在随机水平**：graded_soft 下二阶（有向面积）只占 world signature 约 1.5% 的能量。V6.2（per_level_unit 把二阶放大，并用 order negative 训练）能学会。
- 半段交换里 50% 是动作相同的 false negative。
- 历史上训练时用 order negative 的 V5.1–V6.2 是 67.4–71.4，不用的 V6.3–V7.12 是 69.8–73.2。**没有证据表明"懂片段内顺序"能提高 SR。**

### 5.4 P4：同起点、不同时长（跨尺度）
`runs/LAVA/analysis/cross_scale_probe_20261001/`，前缀约 2409 个、延长约 2808 个 anchor。格式为 acc / hardest。

| 模型 | 前缀（全部） | 前缀 S2 | 延长（全部） | 延长 S2 | 延长 S4 | 延长 S16 |
|---|---|---|---|---|---|---|
| V7 | 0.78 / 0.82 | 0.71 | 0.45 / 0.84 | 0.28 | 0.33 | 0.76 |
| V7.12 | 0.77 / 0.79 | 0.70 | **0.50** / 0.81 | **0.34** | **0.36** | 0.80 |
| V7.13 | 0.74 / 0.78 | 0.70 | 0.55 / 0.76 | 0.39 | 0.43 | 0.85 |
| V6.4 | 0.71 / 0.99 | 0.66 | 0.56 / 0.95 | 0.41 | 0.47 | 0.83 |

- 所有模型几乎都**分不清时长**；延长路径在 S2/S4 甚至比正样本更受偏好。
- 结构性原因：time channel 每步 1/L，所以无论 L 多大，总时间都是 1；时长只能靠空间变化的幅度区分，而 graded_soft 又会压缩幅度。

### 5.5 P4b：只训一种跨尺度 negative，会不会迁移？
`results_v714_v715/`，同一批 anchor、同一口径（不做动作过滤）。

| 模型 | 前缀 | 延长 | 延长 S2 / S4 |
|---|---|---|---|
| V7.12（对照） | 0.77 | 0.50 | 0.34 / 0.36 |
| V7.14（只训延长，H200） | **0.58** ↓ | **0.77** ↑ | 0.67 / 0.73 |
| V7.15（只训前缀，H200） | 0.79 | **0.39** ↓ | 0.25 / 0.25 |

- **训哪种，哪种变好；另一种变差。** 只训延长，模型学到"正确答案偏短"；只训前缀，学到"偏长"。这是**单方向偏好，不是时长感**。
- 训练日志里的前缀准确率 0.88，按 probe 的统一口径只有 0.79。差别来自训练日志只统计通过过滤的 anchor。**训练日志和 probe 的数字不能直接比较。**

### 5.6 P4c：历史上混合尺度训练的版本（V2、V4）
`results_v2_v4/`，只跑到 69/200 个 batch（前缀 581、延长 690 个 anchor）。中断原因是一行候选分数几乎相同，自检的误差/跨度比被放大（V7.12 达到 0.237），不是计算错误；在此之前各模型的误差分别为 V2 0.045、V4 0.071。V4 用 EMA 校准，S16 的延长（32 步）没有校准统计，所以跳过。

| 模型 | 前缀 | 前缀 S2 | 延长 | 延长 S2 / S4 | Cross acc |
|---|---|---|---|---|---|
| V2（混合尺度、全 batch 含不同尺度） | 0.67 | **0.10** | 0.57 | 0.23 / 0.31 | 0.998 |
| V4 final（混合尺度、同尺度 cross） | **0.93** | 0.92 | **0.27** | 0.09 / 0.21 | 0.954 |
| V7.12 | 0.75 | 0.62 | 0.50 | 0.35 / 0.31 | 0.848–0.878 |

- **混合尺度训练没有带来时长感。** V2 batch 里的不同尺度 negative 来自别的 episode，靠场景就能分开（cross acc 0.998），模型不需要学时长。
- V4 有强烈的单向偏好（前缀 0.93，延长 0.27），和 V7.15 同一个方向。

### 5.7 P4d：V7.16（两边同时训练）
`results_v716/`，同 P4b 的 anchor，每个模型误差超过 0.1 的行只有 2–5 行（约 0.1%）。

| 模型 | 前缀 | 前缀 S2 / S16 | 延长 | 延长 S2 / S4 / S16 |
|---|---|---|---|---|
| V7.12 | 0.77 | 0.70 / 0.84 | 0.50 | 0.34 / 0.36 / 0.80 |
| V7.14（只训延长） | 0.58 | 0.53 / 0.63 | 0.77 | 0.67 / 0.73 / 0.92 |
| V7.15（只训前缀） | 0.79 | 0.71 / 0.88 | 0.39 | 0.25 / 0.25 / 0.70 |
| **V7.16（两种都训）** | **0.72** | 0.60 / 0.81 | **0.69** | 0.60 / 0.61 / 0.88 |

两边同时训练基本消除了单方向偏好，但还残留一点"偏短"（前缀 −0.05，S2 −0.10）。

### 5.8 V7.16 的任务交换调查（10-03）

**(a) 按任务拆分的 probe**（`results_bytask/`）：延长准确率 V7.12 → V7.16 的提升在各任务上很均匀，和 SR 变化无关。

| 任务 | 延长 V7.12 → V7.16 | SR 变化 |
|---|---|---|
| stamp_seal | 0.49 → 0.73 | −24 |
| turn_switch | 0.47 → 0.69 | −18 |
| hanging_mug | 0.52 → 0.75 | −8 |
| move_stapler_pad / stack_blocks_two | 0.47 → 0.72 / 0.54 → 0.76 | −2 / −2 |
| scan_object | 0.51 → 0.68 | +4 |
| press_stapler | 0.49 → 0.59 | +2 |
| open_microwave | 0.48 → 0.55（提升最小） | **+22** |

**(b) 离线统计**（训练采样方式模拟，每任务约 60 个 episode × 60 个 anchor；夹爪开合 = 第 6 或 13 维在窗口内变化 > 0.3）：

| 任务 | 延长可用 | 静止被滤 | 超出末尾 | 2L / episode | 延长段跨夹爪开合 |
|---|---|---|---|---|---|
| open_microwave | 0.39 | **0.58** | 0.02 | 2.4% | 0.02 |
| stamp_seal | 0.70 | 0.19 | 0.11 | 8.4% | **0.12** |
| turn_switch | 0.47 | 0.37 | 0.16 | **11.7%** | 0.00 |
| 其余 7 个任务 | 0.39–0.80 | 0.14–0.48 | 0.04–0.17 | 3.8–11.2% | 0.05–0.12 |

open_microwave 拿到的延长 negative 反而最少；"跨阶段"只能解释 stamp_seal，解释不了 turn_switch。

**(c) 按场景 seed 配对**（同一批 eval 场景）：

| 任务 | 只有 V7.12 成功 | 只有 V7.16 成功 | 符号检验 | 补充 |
|---|---|---|---|---|
| stamp_seal | 16 | 4 | p ≈ 0.01 | 这 16 个场景中 V7.14（H200）也失败 11 个 |
| turn_switch | 12 | 3 | p ≈ 0.04 | |
| open_microwave（33 个共同 seed） | 0 | 7 | p ≈ 0.02 | |
| hanging_mug（45 个共同 seed） | 10 | 6 | 不显著 | |

**(d) 录像**：抽查的失败都是"到了目标附近、做不出最后一小段动作，直到 400 步超时"（turn_switch 停在开关旁不拨动；stamp_seal 在目标上方悬停或反复抓取）。用画面变化量做的自动统计只在 turn_switch 上测到"卡住"（V7.16 11/24，V7.12 5/15），stamp_seal 的悬停因为有小幅晃动没测出来，所以这一点没能完整量化。

**结论**：时长表征的提升在各任务上均匀，SR 的变化却高度依赖任务，所以 SR 的变化不是通过"这个任务学到了什么"产生的。最可能的解释是 WorldLens 梯度压力变大（梯度比 0.45 → 0.77）对共享策略表征的整体扰动，精细接触类任务对此更敏感。V7.18（V7.12，λ = 0.017，不加新 negative）用来检验这个解释。

---

## 6. 对设计有帮助的结论

**评测与比较**

1. 只在同一训练 GPU、同一 eval GPU 上比较版本。训练 GPU 的影响约 5 个点；eval GPU 0–2 个点；eval seed 约 ±1 个点；单任务约 ±7 个点。
2. 两个任务（adjust_bottle、grab_roller）一直是 100%，10 任务平均会低估难任务上的变化。同时报告 8 任务平均。
3. 训练日志里的任何指标都不能预测 SR（19 个 stage1 run：梯度比 r = +0.19 / Spearman −0.04；candidate acc +0.28 / +0.38；WorldLens loss −0.28 / −0.59）。之前提出的"WorldLens 梯度干扰策略"假设因此被撤回：V6.1 的梯度比最高（0.92），SR 也是当时最高（71.4）。

**Negative 设计**

4. V7（只有 batch 内约 15 个 cross，没有 same-episode）63.8，V7.12（1 same + 4 cross）73.2，同一台设备，配置只差 negative。negative 结构影响很大，但还没分清是 same-episode 的作用，还是 cross 数量（15 对 4）的作用。
5. same-episode 4 条换成 1 条不掉分（V6.4 均值 71.55 → V7.11 73.0）；换成近距离难例反而掉 5.6 个点（V7.13）。**均匀采样、偏远距离的那条 same-episode negative 的作用，不是"越难越好"。**
6. FiLM 不影响 SR（V7.11 73.0 对 V7.12 73.2），但会让 cross 变得很容易（0.97 对 0.81），还多花约 25% 的训练时间，所以关掉。
7. **"模型分不开"不等于"值得训练"**：近距离（V7.13 训练后没学会）、片段内顺序（二阶能量太小，历史 SR 不支持）都是反例。新加一种 negative 之前，先用 probe 看现有模型在它上面的表现；训练后再用**同一口径**的 probe 确认真的学会了。
8. **时长是一个真实的盲区，而且学得会**（V7.14 训练后延长从 0.50 升到 0.77）。单侧的 negative 只会让模型往另一侧偏；两侧同时加（V7.16）在表征上基本解决了，但 SR 没有提高（70.6 对 73.2），而是造成了任务交换。**表征指标的提升不等于 SR 提升**，这再次印证了第 3 条。
8b. **评估要看逐任务、逐场景**：V7.16 平均只差 2.6 个点，背后是三个任务各 ±20 个点的交换。按场景 seed 配对的符号检验，比只看平均值敏感得多。

**尺度与数据**

9. 尺度上限受 32 步动作 chunk 限制（L ≤ 31）。目前 S1/S2 的 loss 最高、梯度最大，却有最多的 false negative（近距离 S1 58%、S2 35%）。去掉 S1，或者降低它的权重，值得一试。
10. Episode 长度差异很大（88–1566 帧，中位数 149），同一个 L 在不同任务里代表的阶段跨度完全不同：S16 在 grab_roller 里约占 1/6 个 episode，在 open_microwave 里约占 2%。
11. False negative 需要按动作过滤：静止片段在 S1/S2 很常见。目前用的阈值（`action_rel ≥ 0.25`，路径长度 ≥ 0.25×）是经验值，关节向量里也包含夹爪维度。

---

## 7. 监控指标说明（训练 CSV）

日志在 `runs/LAVA/robotwin/stage1/<run>/sft_*/log/train_loss_*.csv`，每步一行。被抢占续跑的 run 会有多个 CSV，应按 `Global_Step` 合并，后写的覆盖先写的。

### 7.1 基础
- `Loss_Flow`、`Loss_Future`：策略的 flow-matching loss 和未来特征 loss。
- `Loss_WorldLens`、`Lambda_WorldLens`、`Weighted_WorldLens`、`WorldLens_Base_Ratio`：WorldLens loss、当前权重（前 5% 步数从 0 预热）、加权后的值、相对策略 loss 的比例。
- `Candidate_Acc`、`Retrieval_Acc`：正样本在全部候选里排第一的比例（`batch` 模式下用 `Retrieval_Acc`）。**候选集合不同的版本之间不能比较。**
- `Loss_S{L}`、`Candidate_Acc_S{L}`、`Pos_Sim_S{L}`：按尺度拆分。
- `Loss_WorldLens_Executed` / `_Tail`、`WorldLens_Executed_Path_Ratio`：路径落在被执行的前 16 步之内 / 之外。

### 7.2 episode_balanced 分类指标（V7.11 起）
- `Same_Episode_Acc`、`Cross_Episode_Acc`：正样本胜过**所有** same-episode / cross 候选的比例。**这是主要指标。**
- `Same_Episode_Mass_Fraction`：同一 batch 里，same-episode 候选的 softmax 概率之和 ÷ 全部 negative 的概率之和。随机基准是 `Same_Episode_Mass_Uniform`（1 same + 4 cross 时为 0.2）。这是**相对量**，cross 越容易它越高，不能单独解读。
- `Hardest_Is_Same_Episode`：same-episode 比所有 cross 都难的比例（随机基准 0.2）。
- `*_Prob_Per_Candidate`：每个候选平均分到的概率，不同类别之间可以直接比。
- `Same_Task_Cross_Fraction`、`Same_Task_Cross_Acc`、`Cross_Task_Cross_Acc`：cross 按是否同任务拆分。
- `Same_Episode_Distance_Over_L`（以及 `_Min`）：same-episode negative 与正样本的距离（以 L 为单位）。
- 按尺度：`Same_Episode_Mass_Fraction_S{L}`、`Hardest_Is_Same_Episode_S{L}`、`Same_Episode_Acc_S{L}`、`Cross_Episode_Acc_S{L}`。
- `EB_World_Path_Count`：每步经过 world Q-Former 的路径数（复用编码时约为 2M）。

### 7.3 距离分档（V7.13 起的代码）
- `Same_Episode_Acc_{Near,Mid,Far}`、`Same_Episode_Band_Fraction_*`：按距离档统计 same-episode 的准确率和占比。
- `Same_Episode_Sampled_{Near,Mid,Far,None}`、`Same_Episode_Rejected_Fraction`、`Same_Episode_Action_Rel`：near_filtered 采样器的统计。

### 7.4 跨尺度（V7.14 起）
- `Cross_Scale_{Extend,Prefix}_Availability`：本步有该 negative 的 anchor 比例。
- `_Ok`、`_Static`、`_Boundary`、`_Too_Short`：可用、因静止被过滤、超出 episode 末尾、S1 无法取前缀，四者的比例。
- `_Acc`（以及 `_Acc_S{L}`）、`_Hardest`、`_Probability`：只在可用的 anchor 上统计。

### 7.5 梯度与系统
- `Grad_Norm`、`Grad_Norm_WorldLens_Branch`、`QFormer_Grad_Norm`、`Action_Projector_Grad_Norm`。最后两个每 200 步才记录一次（`worldlens_grad_diagnostics_interval`），其余步为 NaN。
- `Weighted_Grad_Ratio`（以及 `_B9_10`、`_B11_12` 等）：λ × WorldLens 梯度 ÷ 策略梯度，在共享参数上计算。
- `Grad_Cos_Shared`：WorldLens 梯度与策略梯度在共享参数上的余弦（通常接近 0）。
- `Update_Time_s`、`Data_Time_s`、`GPU_Peak_Allocated_GB`。
- Signature 几何：`World_LogSig_L2_Energy_Fraction` 约 0.015（V6.4），也就是二阶几乎不起作用。

---

## 8. 数据与采样事实

- 训练数据 `robotwin_200_10`：2485 个 episode（每个任务约 200 randomized + 50 clean）。帧数均值 233，中位数 149，范围 88–1566。

| 任务 | 平均帧数 | 范围 |
|---|---|---|
| grab_roller | 96 | 88–107 |
| turn_switch | 99 | 91–124 |
| press_stapler | 119 | 113–132 |
| adjust_bottle | 142 | 127–176 |
| stamp_seal | 144 | 134–164 |
| move_stapler_pad | 155 | 137–179 |
| scan_object | 169 | 158–221 |
| stack_blocks_two | 316 | 290–408 |
| hanging_mug | 337 | 326–369 |
| open_microwave | 748 | 419–1566 |

- 尺度**按 batch** 选，不按 episode：每个 batch 一个 L，5 个 batch 一轮，顺序打乱。
- 每个样本是某个 episode 里的一个观测帧 t。按任务和 episode 均衡的概率，约 1/8 的样本成为 WorldLens anchor。
- 正样本路径 [t+s, t+s+L] 限制在 32 步动作 chunk 之内：s ∈ [0, 31 − L]，episode 末尾附近会再收窄。
- 关节动作 `joint_action/vector`（14 维）的行号就是帧号，可以直接用来做动作过滤。

---

## 9. 待解决的问题与建议的下一步

| 优先级 | 实验 | 要回答的问题 | 成本 |
|---|---|---|---|
| 优先级 | 实验 | 要回答的问题 | 状态 / 成本 |
|---|---|---|---|
| 1 | **V7.17：V7.12，same-episode = 0** | V7 掉分是因为缺 same-episode，还是 cross 结构？ | 已提交（7737003），排在 NVL 上 |
| 2 | **V7.18：V7.12，λ = 0.017** | V7.16 的任务交换是不是梯度压力造成的？ | 已提交（7738034），排在 V7.17 之后 |
| 3 | V7.19：V7.12，尺度 {2, 4, 8, 16}（去掉 S1） | S1 的噪声梯度是否在拖累？ | 只改 config，约 12.5 小时 |
| 4 | 新 negative 的 probe：同任务同阶段、小幅时间平移 | 是否存在值得训练的新盲区？ | A4000 上各约 1 小时 |
| 5 | 对称 InfoNCE（world 作为 anchor，在 action 中找） | 给 action 一侧加 negative 是否有帮助？ | 需要改代码，成本小 |
| 6 | V7.12 在 H200 上训练 | 给 V7.14 / V7.15（H200）一个同硬件对照 | 只改 config，约 12 小时 |
| 7 | 按任务时长归一化的尺度 | 让同一尺度在不同任务里对应相近的阶段跨度 | 需要改代码 |

不建议继续做的方向：近距离 same-episode（V7.13 已经否定）、反转顺序（太容易）、片段内顺序 / 半段交换（学不会，历史 SR 也不支持）、继续细调跨尺度 negative（V7.16 已说明时长表征不能直接带来 SR）。

---

## 10. 工程与可复现性

- **冻结快照**：每个 run 在 `runs/LAVA/robotwin/stage1/<run>/provenance/` 下保存 `source/` 和 `source_sha256.json`，sbatch 启动时校验哈希。另外有 `submission.json`、`resubmission_*.json` 和 `cancelled_*.json` 记录提交、重提交和取消的原因。
- **冒烟测试**：复制训练 sbatch，改用小显存卡（RTX A4000）、batch 32、`timeout 1500`，SAVE_DIR 指向共享盘上的目录并软链接冻结源码；检查约 100 行 CSV 后 `scancel`。
- **GitHub**（`Kaixi66/LAVA`，`main`）：
  - `26685f7`：V6.5/V6.6、projected third-order、LIBERO loader
  - `9315d22`：V7.11–V7.13、分类监控、复用编码、near_filtered
  - `9118e7a`：V7.14/V7.15 跨尺度 negative
  - `7ceb2d3`：V7.16，以及修复跨尺度输入在未开复用时崩溃的问题
- **发现并修复的 bug**：
  - near_filtered 分支采到起点却没有加载 negative 图像：提交前被单元测试抓到。
  - collate 总是生成 `cross_scale_extension_pixel_values`，导致未开复用的 `episode_balanced`（V6.4、V7.11 这类配置）用新代码运行时报错：在 `7ceb2d3` 修复，对已经跑完的实验没有影响。
- **测试**：`lila/tests/test_worldlens_episode_balanced.py` 等共 115 个测试，覆盖复用编码的等价性、near_filtered、跨尺度 signature 与直接编码一致、梯度连通等。

---

## 附录 A：全部 eval（`summary.txt` 汇总，共 48 次 + 3 次只记录在 9-10 CSV 里的 baseline）

| run | 训练 ckpt | eval job | eval GPU | seed | 平均 | adjust | grab | hang | move | micro | press | scan | stack | stamp | turn |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1h100nvl（V1） | stage2/e4 | 7372891 | l40s | 0 | **64.2** | 100 | 100 | 52 | 32 | 34 | 96 | 64 | 64 | 30 | 70 |
| v1_stage1e12_1h100nvl | stage1/e12 | 7388210 | l40s | 0 | **58.8** | 100 | 100 | 26 | 26 | 4 | 94 | 72 | 72 | 26 | 68 |
| layer6_1h100nvl | stage1/e12 | 7397798 | l40s | 0 | **70.2** | 100 | 100 | 72 | 38 | 34 | 94 | 80 | 76 | 40 | 68 |
| layer6_1h100nvl | stage2/e4 | 7397813 | l40s | 0 | **69.4** | 100 | 100 | 22 | 34 | 70 | 96 | 80 | 78 | 46 | 68 |
| layer6_stage2_noworldlens_1h100sxm | stage2/e4 | 7399911 | l40s | 0 | **69.2** | 100 | 100 | 20 | 48 | 66 | 96 | 86 | 64 | 40 | 72 |
| v2_1h100nvl | stage2/e4 | 7376325 | l40s | 0 | **63.8** | 100 | 100 | 48 | 34 | 18 | 98 | 70 | 74 | 38 | 58 |
| v2_stage1e12_1h100nvl | stage1/e12 | 7381839 | l40s | 0 | **71.0** | 100 | 100 | 70 | 42 | 32 | 96 | 80 | 80 | 42 | 68 |
| v2_stage2_noworldlens_1h100sxm | stage2/e4 | 7399912 | l40s | 0 | **67.8** | 100 | 100 | 50 | 40 | 28 | 96 | 78 | 76 | 42 | 68 |
| v3_1h100nvl | stage2/e4 | 7392245 | l40s | 0 | **61.6** | 100 | 100 | 14 | 44 | 36 | 96 | 80 | 44 | 38 | 64 |
| v3_stage1e12_1h100nvl | stage1/e12 | 7405112 | l40s | 0 | **68.8** | 100 | 100 | 72 | 30 | 32 | 92 | 78 | 64 | 48 | 72 |
| v4_1h100nvl | stage2/e4 | 7405921 | l40s | 0 | **64.6** | 100 | 100 | 38 | 32 | 46 | 94 | 88 | 46 | 34 | 68 |
| v4_cont16_cos001to0_1h100sxm | continuous/e16 | 7414537 | l40s | 0 | **67.6** | 100 | 100 | 44 | 36 | 38 | 98 | 84 | 64 | 50 | 62 |
| v4_cont16_dyn001to0003_1h100nvl | continuous/e16 | 7414471 | l40s | 0 | **69.2** | 100 | 100 | 40 | 48 | 38 | 94 | 88 | 80 | 42 | 62 |
| v4_cont16_l001_1h100sxm | continuous/e16 | 7408952 | l40s | 0 | **70.4** | 100 | 100 | 36 | 48 | 52 | 94 | 80 | 86 | 44 | 64 |
| v4_final_l001_1h100sxm | stage1/e12 | 7408953 | l40s | 0 | **70.6** | 100 | 100 | 42 | 60 | 52 | 92 | 80 | 70 | 44 | 66 |
| v4_l0003_1h100sxm | stage1/e12 | 7408951 | l40s | 0 | **61.0** | 98 | 100 | 42 | 32 | 0 | 98 | 74 | 66 | 36 | 64 |
| v4_s2l0003_from_s1l001_1h100nvl | stage2/e4 | 7414312 | l40s | 0 | **61.6** | 100 | 100 | 26 | 32 | 46 | 94 | 80 | 46 | 34 | 58 |
| v5_actionsim_final_1h100nvl | stage1/e12 | 7426101 | l40s | 0 | **71.2** | 100 | 100 | 40 | 34 | 70 | 94 | 80 | 60 | 58 | 76 |
| v5_qflr025_final_1h100nvl | stage1/e12 | 7432921 | l40s | 0 | **67.6** | 100 | 100 | 46 | 42 | 44 | 92 | 78 | 78 | 40 | 56 |
| v5.1_actionsim_final_1h100nvl | stage1/e12 | 7442636 | l40s | 0 | **67.4** | 100 | 100 | 42 | 26 | 50 | 96 | 82 | 62 | 44 | 72 |
| v5.2_1h100nvl | stage1/e12 | 7481711 | l40s | 0 | **69.4** | 100 | 100 | 74 | 28 | 34 | 96 | 78 | 76 | 44 | 64 |
| v5.2_batchmean_1h100nvl | stage1/e12 | 7497813 | l40s | 0 | **69.4** | 100 | 100 | 34 | 38 | 64 | 100 | 78 | 68 | 56 | 56 |
| v6_1h100nvl | stage1/e12 | 7481709 | l40s | 0 | **68.0** | 100 | 100 | 30 | 36 | 50 | 98 | 90 | 68 | 34 | 74 |
| v6.1_1h100nvl | stage1/e12 | 7484015 | l40s | 0 | **71.4** | 100 | 100 | 40 | 44 | 60 | 96 | 82 | 80 | 52 | 60 |
| v6.2_1h100nvl | stage1/e12 | 7497587 | l40s | 0 | **68.4** | 100 | 100 | 36 | 34 | 54 | 98 | 86 | 66 | 46 | 64 |
| v6.3_1h100nvl | stage1/e12 | 7513386 | l40s | 0 | **69.8** | 100 | 100 | 52 | 40 | 58 | 94 | 84 | 68 | 44 | 58 |
| v6.4_1h100nvl | stage1/e12 | 7537508 | l40s | 0 | **72.2** | 100 | 100 | 62 | 42 | 58 | 90 | 80 | 66 | 56 | 68 |
| v6.4_1h100nvl | stage1/e12 | 7537509 | l40s | 1 | **71.8** | 100 | 100 | 60 | 34 | 64 | 92 | 68 | 84 | 52 | 64 |
| v6.4_1h100nvl | stage1/e12 | 7546900 | l40s | 2 | **70.8** | 100 | 100 | 50 | 30 | 48 | 86 | 86 | 86 | 48 | 74 |
| v6.4_1h100nvl | stage1/e12 | 7546929 | rtx6000bw-mq | 3 | **71.4** | 100 | 100 | 64 | 40 | 40 | 90 | 80 | 90 | 50 | 60 |
| v6.5_action8_1a100 | stage1/e12 | 7579192 | l40s | 0 | **73.8** | 100 | 100 | 54 | 44 | 60 | 94 | 82 | 86 | 52 | 66 |
| v6.5_action8_1h100nvl | stage1/e12 | 7547470 | l40s | 0 | **71.0** | 100 | 100 | 44 | 32 | 64 | 96 | 82 | 74 | 46 | 72 |
| v6.5_action8_1h100nvl | stage1/e12 | 7579190 | l40s | 1 | **73.2** | 100 | 100 | 52 | 20 | 64 | 94 | 80 | 90 | 66 | 66 |
| v6.5_action8_1h100nvl | stage1/e12 | 7579191 | l40s | 2 | **70.8** | 100 | 100 | 48 | 30 | 54 | 94 | 80 | 88 | 50 | 64 |
| v6.6_projected3_action8_1h100nvl | stage1/e12 | 7590739 | l40s | 0 | **71.2** | 100 | 100 | 54 | 38 | 60 | 92 | 88 | 76 | 50 | 54 |
| v6.6_projected3_action8_1h100nvl | stage1/e12 | 7590740 | l40s | 1 | **72.2** | 100 | 100 | 48 | 38 | 70 | 96 | 72 | 90 | 62 | 46 |
| v6.6_projected3_action8_1h100nvl | stage1/e12 | 7590741 | l40s | 2 | **70.8** | 100 | 100 | 62 | 28 | 56 | 86 | 78 | 88 | 56 | 54 |
| v7_1h100nvl | stage1/e12 | 7625460 | l40s | 0 | **63.8** | 100 | 100 | 26 | 32 | 60 | 98 | 80 | 56 | 30 | 56 |
| v7.1_1h100nvl | stage1/e12 | 7683600 | l40s | 0 | **70.4** | 100 | 100 | 28 | 48 | 56 | 98 | 80 | 76 | 52 | 66 |
| v7.11_1h100nvl | stage1/e12 | 7684989 | l40s | 0 | **73.0** | 100 | 100 | 64 | 32 | 42 | 92 | 84 | 84 | 64 | 68 |
| v7.12_1h100nvl | stage1/e12 | 7696386 | l40s | 0 | **73.2** | 100 | 100 | 56 | 42 | 48 | 94 | 78 | 82 | 62 | 70 |
| v7.13_1h100nvl | stage1/e12 | 7704221 | l40s | 0 | **67.6** | 100 | 100 | 46 | 36 | 42 | 98 | 70 | 74 | 52 | 58 |
| v7.15_1h200 | stage1/e12 | 7712095 | l40s | 0 | **70.4** | 100 | 100 | 54 | 34 | 44 | 94 | 84 | 82 | 48 | 64 |
| lila-wam_stage1e12_1h100nvl（baseline） | stage1/e12 | 7399161 | l40s | 0 | **68.6** | 100 | 100 | 58 | 32 | 24 | 94 | 80 | 88 | 42 | 68 |
| lila-wam_1h100nvl（baseline） | stage2/e4 | 7363220 | l40s | 0 | **75.4** | 100 | 100 | 66 | 48 | 74 | 92 | 82 | 86 | 40 | 66 |
| lila-wam_1h100nvl（baseline） | stage2/e4 | 7361442 | rtxa6000 | 0 | **73.6** | 100 | 100 | 64 | 46 | 54 | 88 | 84 | 80 | 44 | 76 |
| lila-wam_1a6000（baseline） | stage2/e4 | 7361418 | rtxa6000 | 0 | **73.6** | 100 | 100 | 66 | 50 | 40 | 90 | 82 | 90 | 46 | 72 |
| lila-wam_1a100（baseline） | stage2/e4 | 7353335 | rtx6000ada | 0 | **72.6** | 100 | 100 | 50 | 36 | 68 | 88 | 84 | 86 | 38 | 76 |
| lila-wam_1a100（baseline） | stage2/e4 | 7353341 | l40s | 0 | **72.6** | 100 | 100 | 48 | 42 | 70 | 84 | 88 | 78 | 42 | 74 |
| lila-wam_1rtx6000bwmq（baseline） | stage2/e4 | 7353208 | rtx6000bw-mq | 0 | **70.6** | 100 | 100 | 68 | 40 | 34 | 96 | 80 | 74 | 42 | 72 |
| lila-wam_1l40s（baseline） | stage2/e4 | 7353987 | l40s | 0 | **70.2** | 100 | 100 | 58 | 36 | 48 | 92 | 70 | 84 | 42 | 72 |
| lila-wam_1rtx6000ada（baseline） | stage2/e4 | 7361417 | rtx6000ada | 0 | **63.8** | 100 | 100 | 36 | 32 | 30 | 84 | 84 | 66 | 46 | 60 |

## 附录 B：路径

| 内容 | 路径 |
|---|---|
| 代码仓库 | `LiLa-WAM`（GitHub `Kaixi66/LAVA`） |
| 训练 run（快照、日志、checkpoint） | `runs/LAVA/robotwin/stage1/<run>/` |
| Eval 结果 | `runs/LAVA/robotwin/eval/<run>/demo_clean/<gpu>_job_<id>/summary.txt` |
| Baseline eval | `runs/robotwin/eval/` |
| Slurm 日志 | `runs/slurm/` |
| Probe P1 | `runs/LAVA/analysis/hard_negative_probe_20260928/` |
| Probe P2 | `runs/LAVA/analysis/same_episode_distance_probe_20260929/` |
| Probe P3 | `runs/LAVA/analysis/reversed_order_probe_20260930/` |
| Probe P4 / P4b / P4c | `runs/LAVA/analysis/cross_scale_probe_20261001/`（`results/`、`results_v714_v715/`、`results_v2_v4/`） |
| 历史 SR 汇总（9-10） | `runs/LAVA/analysis/sr_history_20260910/` |
