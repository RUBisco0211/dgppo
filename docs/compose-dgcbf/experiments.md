# MPE 实验记录

[结果汇总](results.md)列出同规模对照。下文的“局部补偿”统一指 Compose。3→5 表示训练用 3 个智能体，直接在 5 个智能体上评估。除非另有说明，每个训练种子使用评估种子 1234 的同一批 64 个初始场景。

## Recovery 补充实验

### 逐种子评估

每格依次为 **任务完成 / 碰撞 / 无碰撞完成** 的场数，分母均为 64。两个环境的三个训练种子均通过三个规模的评估核验。本表保留原始批次的最终权重结果。

| 环境 | 训练种子 | 3→3 | 3→5 | 3→7 |
|---|---:|---:|---:|---:|
| MPESpread | 0 | 54 / 1 / 54 | 45 / 4 / 42 | 24 / 11 / 21 |
| MPESpread | 1 | 49 / 4 / 46 | 36 / 8 / 35 | 32 / 17 / 22 |
| MPESpread | 2 | 2 / 4 / 2 | 0 / 20 / 0 | 0 / 40 / 0 |
| MPETarget | 0 | 56 / 9 / 51 | 49 / 19 / 38 | 30 / 36 / 13 |
| MPETarget | 1 | 61 / 5 / 57 | 56 / 17 / 42 | 47 / 35 / 20 |
| MPETarget | 2 | 40 / 6 / 37 | 15 / 25 / 10 | 2 / 36 / 1 |

本机批次位于 `runs/mpe-recovery/spread-g2/` 和 `runs/mpe-recovery/target-g3/`。对应文件为 `<环境>-s<训练种子>-n<评估人数>.json`，每组的权重和评估核验结果见批次内的 `status.json`。表中场数按逐轨迹距离和 `unsafe_agents` 重算，并与核验结果交叉检查。以上为本地数据快照。

### 复现设置

在仓库根目录激活 `dgppo` 后，`python scripts/run_mpe_recovery.py plan` 可预览计划。可按 `--env` 和 `--seed` 选择单组。[批次脚本](../../scripts/run_mpe_recovery.py)的 `launch --batch <新批次名> --gpu <本机编号>` 用于显式启动，输出目录为 `runs/mpe-recovery/<新批次名>/`。脚本不会覆盖已有目录或自动恢复中断的训练。

- Spread 和 Target 各有三个训练种子，均为 3 个智能体、3 个障碍物。沿用 Compose 配置，仅启用 `--recovery-horizon 8`。保留现有熵采样和默认计算精度。每组独立从头训练，步号 0 至 100000，每 1000 步评估和存档，最终使用更新后的 100001。历史 Spread Compose seed 0 曾从 30001 恢复，分析时需注明。
- 每组用评估 seed 1234 跑 3、5、7 个智能体各 64 条轨迹。Spread 按每个目标离最近智能体的距离统计，Target 按分配目标统计。任一时刻进入 0.05 范围算该目标到达，沿用评估脚本的 `unsafe_agents` 口径。逐场景 JSON 与汇总分开保存，汇总包含完成、碰撞和无碰撞完成场数。
- 断点续训可能改变熵采样随机流。分析时单独标注中断及恢复位置。

### 训练中后期的配对复评

2026-12-22 在本机 CPU 复评 Compose 与 Recovery，使用同一批 64 个场景和三个训练种子，固定 3→3。两种方法共 78 份权重、4,992 条轨迹。每格为 **任务完成 / 碰撞 / 无碰撞完成**，分母为 192。`100000` 是最后一次更新前的快照，`100001` 是更新后的最终权重。部分场景的判定与原始评估有差异，主表沿用原始批次，以下仅用于分析训练变化。

| 环境 | 更新次数 | Compose | Recovery |
|---|---:|---:|---:|
| Spread | 75000 | 159 / 16 / 148 | 118 / 12 / 110 |
| Spread | 90000 | 163 / 6 / 159 | 166 / 7 / 160 |
| Spread | 95000 | 177 / 5 / 173 | 166 / 9 / 159 |
| Spread | 99000 | 173 / 8 / 167 | 165 / 7 / 159 |
| Spread | 100000 | 173 / 5 / 169 | 103 / 9 / 101 |
| Spread | 100001 | 172 / 4 / 169 | 106 / 9 / 103 |
| Target | 45000 | 167 / 75 / 103 | 176 / 77 / 110 |
| Target | 50000 | 184 / 64 / 125 | 180 / 77 / 111 |
| Target | 60000 | 184 / 45 / 142 | 156 / 36 / 131 |
| Target | 75000 | 190 / 40 / 151 | 180 / 38 / 146 |
| Target | 90000 | 185 / 35 / 154 | 162 / 23 / 146 |
| Target | 100000 | 187 / 23 / 165 | 155 / 21 / 141 |
| Target | 100001 | 187 / 23 / 165 | 157 / 20 / 144 |

**Spread。** Recovery 种子 2 在 99000、100000 和 100001 的无碰撞完成数分别为 59、0、2。99000 时无碰撞完成的 59 场中，最终仍有 2 场无碰撞完成，53 场无碰撞但未完成，4 场碰撞且未完成。种子 0、1 合计从 100 场变为 101 场。由此可以把主要退化定位在种子 2 的最后 1,000 次更新内。即使回到 99000，三个种子的 Recovery 无碰撞完成仍比同一步的 Compose 少 8 场。

**Target。** Recovery 种子 2 的无碰撞完成数从 45000 的 33 场升至 60000 的 49 场，75000 为 44 场，最终为 37 场。75000 至最终，原本无碰撞完成的场景有 12 场变为无碰撞未完成，另有 5 场新增无碰撞完成。12 场中有 10 场仅一名智能体未达标。作为敏感性检查，即使将到达半径从 0.05 放宽至 0.10，仍有 8 场未完成。正式阈值始终为 0.05。

**训练信号复核。** 用 Recovery 种子 2 的训练日志，在同一批样本上比较开关恢复项的差异。每次更新共 128 个环境 × 128 步 × 3 个智能体。额外关闭比例为 `recovery/closed` 除以 49,152。加权额外惩罚为 `recovery/penalty_increase` 除以 49,152，再乘当时的安全权重。下表对更新取均值，区间不含右端点。

| 环境 | 更新区间 | 全部任务门控开启率 | 恢复项额外关闭比例 | 加权额外惩罚 |
|---|---|---:|---:|---:|
| Spread | 99000–99500 | 99.934% | 0.0107% | 0.00125 |
| Spread | 99700–99800 | 9.023% | 0.0877% | 0.00611 |
| Target | 70000–75000 | 98.289% | 0.1728% | 0.00965 |
| Target | 75000–80000 | 98.686% | 0.1248% | 0.01262 |

Spread 失稳时，按同一批数据重算，关闭恢复项只能多放行约 0.088 个百分点的样本。Target 在 75k 后额外关闭比例下降，安全权重从 2 提高至 4，加权额外惩罚反而上升。以上统计描述固定数据上的即时差异，无法判断若更早调整训练信号，策略会如何演变。中间快照只用于诊断，未依据测试结果挑选替代权重。

本机数据目录为 `runs/mpe-recovery/diagnostics/paired-v1/`。`plan.json` 保存权重来源和校验值，`episodes/` 保存逐轨迹数据，`by-seed.csv`、`summary.csv`、`paired.csv` 分别记录逐种子计数、汇总和同场景下两种方法判定不同的场数。

### 冻结策略诊断与 Actor 回放修复

在上面的 78 份权重中，复查了两种方法的全部 12 份最终权重，以及种子 2 的 18 份中间快照。每份权重重放 64 个固定场景，另用快照中保存的训练随机键在 CPU 上生成一个 128 条轨迹的随机批次。1,920 条确定性轨迹的完成与碰撞标记均与上面的 CPU 复评一致。随机批次用于同批对照，不能视作原 GPU 训练轨迹的精确复现。全程没有更新参数。

**动作概率重算。** [随机采样器](../../dgppo/trainer/utils.py#L38-L56)存储动作前的 RNN 记忆。上述实验使用的旧版 Actor 在回放时每 16 步将记忆清零，再重算动作概率。固定策略参数，每份权重核对 128 × 128 × 3 个动作。各回合第一段的概率比均为 1，后续各段有偏差。共 1,474,560 个动作中，33,064 个概率比超出 [0.75, 1.25]。使用采样时对应的片段起点记忆后，全部概率比在本次 CPU 测试中均为 1。该指标只计算概率比越界，实际 PPO 裁剪还取决于优势符号。

**任务退化。** Spread 的 Recovery 种子 2 从 99k 到最终权重，末帧至少一名智能体位于地图边界的场次从 4/64 升至 63/64。最终有 107/192 名智能体在最后 32 个采样时刻中至少 16 次位于边界。边界按横坐标或纵坐标恰为 0 或 1.5 统计。[环境](../../dgppo/env/mpe/base.py#L243-L246)裁剪位置，碰撞指标只统计智能体间和障碍物碰撞。Target 的 Recovery 种子 2 在 75k 后失去的 12 场无碰撞完成涉及 14 名未到达的智能体。其中 5 名曾触及边界，4 名在最后 32 个采样时刻内路径长度小于 0.05。两组可能重叠。对这些智能体的最终确定性轨迹重算，只有 1 名曾因恢复项额外关闭任务门控。

**恢复判据的区分能力。** 在最终权重的随机批次上，取 Compose 允许、原局部条件不通过、窗口完整且涉事智能体此前至当前无碰撞的样本。每条轨迹仅取首个符合条件的样本，同步时取编号最小者。下表为后续 9 步中同一智能体至少碰撞一次的轨迹数与入组数，合并三个种子。两列均在同一策略生成的数据上事后计算。

| 环境与轨迹来源 | 恢复检查未通过 | 恢复检查通过 |
|---|---:|---:|
| Spread · Compose | 2/6 | 3/37 |
| Spread · Recovery | 11/18 | 10/70 |
| Target · Compose | 14/30 | 5/131 |
| Target · Recovery | 8/24 | 1/135 |

恢复检查使用了同一未来窗口内的证书信息。这种相关性支持继续考察恢复机制，无法证明能预知或防止碰撞。未通过也不等于实际违规。

**修复范围。** 修复前的代码保存在提交 `d5ae3e9`。[共享 Actor 更新](../../dgppo/algo/informarl.py#L423-L458)现使用采样时每段首个动作前的 RNN 状态。DGPPO、Compose 和 Recovery 共用此逻辑。采样过程、Critic、门控、惩罚和调度均保持原样。[回归测试](../../tests/test_recurrent_policy.py)检查同一策略首次回放时的概率比偏差和裁剪比例。后续若已更新参数，概率比可以偏离 1。

**待验证的训练效果。** 建议 Spread 从 99k、Target 从 75k 的同一完整状态做原版与修复版配对续训，另保留同样处理的 Compose 对照。观察终点及中间轨迹的无碰撞完成、边界停留、任务完成、碰撞与累计 cost。若修复后任务退化仍存在，再单独检验恢复额外惩罚的权重。正式算法比较需统一实现。能否降低多种子间的波动仍需验证。

本机目录 `runs/mpe-recovery/diagnostics/frozen-v1/` 保留重放脚本、逐步数据、汇总和诊断时生成的 `actor-carry.patch`。当前版本已包含这项修改。

## 本地训练产物索引

`runs/*/eval-*.json` 保存可入库的逐轨迹评估；`logs/` 保存未入库的训练指标和可续训 checkpoint。主实验按**训练**智能体数、环境、算法组织为 `logs/n<人数>/<环境>/<算法>/<原始 run ID>/`；消融和续训分别放在 `logs/ablation/`、`logs/continuations/`。3→5、3→7 是评估规模变化，不另存训练权重。

| 实验 | 权重目录 | 用途 |
|---|---|---|
| MPESpread 3-agent 主对照 | `logs/n3/MPESpread/{dgppo,compositional_local_dgppo}/` | 两种方法各显示 seed 0、1、2；DGPPO seed 0 是指向 `runs/MPESpread/dgppo/` 中原版权重的链接 |
| MPESpread 5-agent 主对照 | `logs/n5/MPESpread/{dgppo,compositional_local_dgppo}/` | 三 seed；局部补偿 seed 2 的 39k 原段与 GPU 3 续训段须配套保留 |
| MPESpread 7-agent 主对照 | `logs/n7/MPESpread/{dgppo,compositional_local_dgppo}/` | 两种方法各自的中断前段及续训到 100k 的后段 |
| 其他 MPE 主对照 | `logs/n3/{MPETarget,MPELine,MPEFormation}/{dgppo,compositional_local_dgppo}/` | Target、Line、Formation 的配对训练 |
| 100k 后续训 | `logs/continuations/n3/MPESpread/compositional_local_dgppo/` | 原权重续训至 103k、110k 的 run，按原始 run ID 区分 |

局部补偿 seed 0 的主实验 100k run 为 `seed0_1201013322_XJMO`；原 30k run 已清理，其完整续训起点保存在该 100k run 的 `models/30001/`。续训目录中，`seed0_1201142250_CGRW` 是原权重 103k，`seed0_1202102118_CZYU` 是原权重 110k。

## MPESpread

### 评估口径

四个 MPE 环境的 DGPPO 与 Compose 均有三个训练种子的 3→5 和 3→7 评估，共 48 组。各节附逐轨迹数据。

评估均使用 seed 1234；每种规模各有 64 条确定性轨迹，同规模的两种方法使用配对初始场景，每条最多 128 步。`reward` 越高越好；`cost` 是每步所有 agent 和安全通道的最大正 cost，沿轨迹求和后再取轨迹均值。碰撞轨迹指至少有一步正 cost；**到达率**按目标统计，指每个目标在轨迹中曾有任意 agent 进入其 0.05 范围的比例，**全部目标到达**指所有目标均满足此条件，均不要求同一时刻覆盖。这不是逐 agent 到达率。3→3、3→5、3→7 迁移与 5→5 对照均覆盖训练 seed 0、1、2；7→7 从头训练对照仍只覆盖训练 seed 0。

### 3→3 同规模对照

两种方法均为 3 个智能体、3 个障碍物，训练预算为 100k。除 DGPPO 种子 0 的权重名为 `latest` 外，均使用 `100001`。Compose 种子 0 从 `30001` 续训，剩余训练指标见 `logs/n3/MPESpread/compositional_local_dgppo/seed0_1201013322_XJMO/training_metrics.jsonl`。

| 训练 seed | 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达 ↑ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | DGPPO | -0.257 | 0 | 0/64 | 92.2% | 49/64 |
| 0 | 局部补偿 | -0.156 | 0.230 | 2/64 | 95.8% | 57/64 |
| 1 | DGPPO | -0.191 | 0.088 | 2/64 | 95.8% | 56/64 |
| 1 | 局部补偿 | -0.161 | 0.008 | 1/64 | 97.4% | 59/64 |
| 2 | DGPPO | -0.180 | 0.024 | 1/64 | 96.4% | 57/64 |
| 2 | 局部补偿 | -0.161 | 0.432 | 3/64 | 96.9% | 58/64 |
| **三 seed 平均 / 合计** | **DGPPO** | **-0.210** | **0.037** | **3/192** | **94.8%** | **162/192** |
| **三 seed 平均 / 合计** | **局部补偿** | **-0.159** | **0.223** | **6/192** | **96.7%** | **174/192** |

局部补偿版在三个训练 seed 上的 reward 和到达率均较高，但到达率优势从 seed 0 的 3.6 个百分点降至 seed 2 的 0.5 个百分点。安全表现不一致：seed 1 的碰撞及 cost 低于 DGPPO，seed 0、2 则更高。三 seed 合计的碰撞轨迹为 6/192 对 3/192；192 条包含同一批 64 个初始场景在不同训练 seed 下的重复评估，不能当作 192 个独立场景。逐轨迹数据：seed 0 [DGPPO](../../runs/MPESpread/eval-n3-dgppo-100k-final-64.json)、[局部补偿](../../runs/MPESpread/eval-n3-compositional-local-100k-final-64.json)；seed 1 [DGPPO](../../runs/MPESpread/eval-n3-dgppo-seed1-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n3-compositional_local_dgppo-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPESpread/eval-n3-dgppo-seed2-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n3-compositional_local_dgppo-seed2-100k-64.json)。

### 3→5：三个训练 seed 的 100k 零样本泛化

原 DGPPO 与局部补偿版使用上述 3-agent 最终 checkpoint（seed 0 的 DGPPO 为 `latest`，其余均为 `100001`），在 5 agent、3 障碍物、面积 1.5 的 MPESpread 环境中直接评估；每个训练 seed 使用 seed 1234 的相同 64 个初始场景、相同的确定性评估流程。未进行 5-agent 训练。训练时 3-agent 场地面积也是 1.5，因此此处同时增加了智能体密度，与论文附录 C.8 保持密度的 8→512 泛化测试口径不同。

| 训练 seed | 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | agent 全轨迹安全率 ↑ | 到达率 ↑ | 全部目标到达 ↑ | 无碰撞全部到达 ↑ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | DGPPO | -0.256 | **0.251** | **4/64** | **97.8%** | 90.6% | 38/64 | 36/64 |
| 0 | 局部补偿 | **-0.161** | 0.414 | 7/64 | 97.5% | **93.1%** | **47/64** | **42/64** |
| 1 | DGPPO | -0.203 | **0.146** | **5/64** | **97.8%** | 93.1% | 43/64 | **41/64** |
| 1 | 局部补偿 | **-0.184** | 0.697 | 10/64 | 96.2% | **93.4%** | **44/64** | 39/64 |
| 2 | DGPPO | -0.190 | **0.000** | **0/64** | **100.0%** | **93.8%** | **44/64** | **44/64** |
| 2 | 局部补偿 | **-0.183** | 0.257 | 5/64 | 97.2% | 92.8% | 43/64 | 40/64 |
| **三 seed 平均 / 合计** | **DGPPO** | **-0.216** | **0.132** | **9/192** | **98.5%** | **92.5%** | **125/192** | **121/192** |
| **三 seed 平均 / 合计** | **局部补偿** | **-0.176** | **0.456** | **22/192** | **97.0%** | **93.1%** | **134/192** | **121/192** |

补齐三个训练 seed 后，局部补偿版在 3→5 上的 reward 逐 seed 均更高（均值 -0.176 对 -0.216），全部目标到达合计多 9 条（134/192 对 125/192，主要来自 seed 0，seed 2 略低于 DGPPO）。但它的安全指标在三个 seed 上全面弱于 DGPPO：合计碰撞轨迹 22/192 对 9/192，平均 cost 0.456 对 0.132（约 3.5 倍），agent 全轨迹安全率 97.0% 对 98.5%；计入无碰撞约束后，两者的无碰撞全部到达合计打平（均为 121/192）。192 条为同一批 64 个初始场景在三个训练 seed 下的重复评估。

逐轨迹数据：seed 0 [原 DGPPO](../../runs/MPESpread/eval-n5-dgppo-100k-final-64.json)、[局部补偿](../../runs/MPESpread/eval-n5-compositional-local-100k-final-64.json)；seed 1 [DGPPO](../../runs/MPESpread/eval-n5-dgppo-train3-seed1-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n5-compositional_local_dgppo-train3-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPESpread/eval-n5-dgppo-train3-seed2-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n5-compositional_local_dgppo-train3-seed2-100k-64.json)。

### 3→7：三个训练 seed 的 100k 零样本泛化

在 7 agent、3 障碍物、面积 1.5 的环境中，沿用上述三个训练 seed 的 3-agent 最终 checkpoint；评估 seed、64 条初始场景、128 步和到达判定均与 3→5 相同。

| 训练 seed | 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | agent 全轨迹安全率 ↑ | 到达率 ↑ | 全部目标到达 ↑ | 无碰撞全部到达 ↑ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | DGPPO | -0.259 | **0.621** | **10/64** | **96.7%** | 87.5% | 22/64 | **18/64** |
| 0 | 局部补偿 | **-0.172** | 2.115 | 31/64 | 84.4% | **92.4%** | **35/64** | 15/64 |
| 1 | DGPPO | -0.218 | **0.936** | **12/64** | **96.4%** | **91.7%** | **35/64** | **30/64** |
| 1 | 局部补偿 | **-0.196** | 1.779 | 20/64 | 93.3% | 90.2% | 29/64 | 21/64 |
| 2 | DGPPO | -0.195 | **0.163** | **6/64** | **97.8%** | 92.0% | 34/64 | **32/64** |
| 2 | 局部补偿 | **-0.187** | 0.584 | 15/64 | 93.5% | **92.9%** | **37/64** | 29/64 |
| **三 seed 平均 / 合计** | **DGPPO** | **-0.224** | **0.573** | **28/192** | **96.9%** | **90.4%** | **91/192** | **80/192** |
| **三 seed 平均 / 合计** | **局部补偿** | **-0.185** | **1.493** | **66/192** | **90.4%** | **91.8%** | **101/192** | **65/192** |

在这批配对场景中，3→7 下的安全退化在三个训练 seed 上均有出现：局部补偿版在全部三个 seed 上碰撞轨迹均多于 DGPPO（合计 66/192 对 28/192，约 2.36 倍），平均 cost 为 1.493 对 0.573（约 2.6 倍），agent 全轨迹安全率降至 90.4% 对 96.9%。尽管局部补偿版仍保持更高的平均 reward（-0.185 对 -0.224）与略高的全部目标到达（101/192 对 91/192），但无碰撞全部到达在三个 seed 上全部落后于 DGPPO（合计 65/192 对 80/192）。这些结果支持跨训练 seed 的同向观察，不代表已经证明对其他初始场景分布的统计显著性。

逐轨迹数据：seed 0 [原 DGPPO](../../runs/MPESpread/eval-n7-dgppo-train3-100k-seed1234-64.json)、[局部补偿](../../runs/MPESpread/eval-n7-compositional-local-train3-100k-seed1234-64.json)；seed 1 [DGPPO](../../runs/MPESpread/eval-n7-dgppo-train3-seed1-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n7-compositional_local_dgppo-train3-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPESpread/eval-n7-dgppo-train3-seed2-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n7-compositional_local_dgppo-train3-seed2-100k-64.json)。

### 5→5：从头训练 100k 的同预算对照

两种方法均在 5 agent、3 障碍物、面积 1.5 的 MPESpread 上训练至 100k update；训练 seed 为 0、1、2，均使用最终 `100001` checkpoint。每个训练 seed 在评估 seed 1234 的同一批 64 条确定性轨迹上测试，每条最多 128 步。指标定义与上文一致。这是 5→5 训练与评估，不能与前述 3→5 零样本结果混同。

| 训练 seed | 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达 ↑ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | DGPPO | -0.298 | 0.199 | 4/64 | **82.2%** | **22/64** |
| 0 | 局部补偿 | **-0.281** | 1.444 | 5/64 | 78.8% | 19/64 |
| 1 | DGPPO | -0.239 | **0** | **0/64** | 85.3% | 25/64 |
| 1 | 局部补偿 | **-0.164** | 0.113 | 3/64 | **93.4%** | **44/64** |
| 2 | DGPPO | -0.264 | **0.107** | **2/64** | 84.1% | 25/64 |
| 2 | 局部补偿 | **-0.243** | 0.176 | 5/64 | **87.8%** | **34/64** |
| **三 seed 平均 / 合计** | **DGPPO** | **-0.267** | **0.102** | **6/192** | **83.9%** | **72/192** |
| **三 seed 平均 / 合计** | **局部补偿** | **-0.229** | **0.578** | **13/192** | **86.7%** | **97/192** |

局部补偿在三个 seed 上的 reward 都更高；到达率在 seed 0 低 3.4 个百分点，在 seed 1、2 分别高 8.1、3.8 个百分点，三 seed 平均高 2.8 个百分点。它的安全表现三个 seed 均较差：合计碰撞轨迹 13/192 对 6/192，平均 cost 0.578 对 0.102。因此，seed 0 的到达率下降不是稳定现象，但任务收益伴有安全代价。192 条包含同一批 64 个初始场景在不同训练 seed 下的重复评估，不能当作 192 个独立场景。局部补偿 seed 2 在 GPU 1 训练至约 39.5k 后，从完整 `39000` checkpoint 转到 GPU 3 续训至 `100001`；迁移后重做了 39k 至停止点之间的更新。逐轨迹数据：seed 0 [DGPPO](../../runs/MPESpread/eval-n5-dgppo-train5-100k-seed1234-64.json)、[局部补偿](../../runs/MPESpread/eval-n5-compositional_local_dgppo-train5-100k-seed1234-64.json)；seed 1 [DGPPO](../../runs/MPESpread/eval-n5-dgppo-train5-seed1-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n5-compositional_local_dgppo-train5-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPESpread/eval-n5-dgppo-train5-seed2-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n5-compositional_local_dgppo-train5-seed2-100k-64.json)。

### 7→7：从头训练 100k 的同预算对照

两种方法均在 7 agent、3 障碍物、面积 1.5 的 MPESpread 上以 seed 0 训练至 100k update，并使用完整 `100001` checkpoint。DGPPO 从 69k、局部补偿版从 71k 的完整 checkpoint 接续；64 条评估轨迹使用相同初始场景。这与上面的 **3→7 零样本迁移**是不同的训练策略。

| 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达 ↑ |
|---|---:|---:|---:|---:|---:|
| DGPPO | **-0.294** | 1.310 | 4/64 | **70.1%** | **5/64** |
| 局部补偿 | -0.394 | **0.239** | **3/64** | 52.5% | 0/64 |

局部补偿版的平均 cost 低 1.071，碰撞轨迹少 1 条；但到达率低 17.6 个百分点，全部目标到达少 5 条，reward 也更低。这个单 seed 的 7→7 结果显示了安全与任务的反向权衡，不能据此断言多 seed 趋势。逐轨迹数据：[DGPPO](../../runs/MPESpread/eval-n7-dgppo-train7-seed0-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n7-compositional_local_dgppo-train7-seed0-100k-64.json)。

### 100k 后续训至 110k

从局部补偿版完整训练的 `100001` checkpoint（含优化器与随机状态）保留原 `cbf_weight=1.0` 续训至 `103001`，再继续至 `110001`，总计 110k update；原 100k 调度在这一阶段的实际安全权重为 4。以下均为训练 seed 0、评估 seed 1234 的同一批 64 条确定性轨迹；3→5、3→7 是直接迁移评估。

| 评估规模 | checkpoint | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达 ↑ |
|---|---|---:|---:|---:|---:|---:|
| 3→3 | 原 100k | -0.156 | 0.230 | 2/64 | 95.8% | 57/64 |
| 3→3 | 103k | -0.157 | 0 | 0/64 | 96.4% | 57/64 |
| 3→3 | 110k | -0.161 | 0.035 | 1/64 | 96.4% | 57/64 |
| 3→5 | 原 100k | -0.161 | 0.414 | 7/64 | 93.1% | 47/64 |
| 3→5 | 103k | -0.177 | 0.299 | 8/64 | 95.0% | 48/64 |
| 3→5 | 110k | -0.168 | 0.197 | 4/64 | 91.6% | 40/64 |
| 3→7 | 原 100k | -0.172 | 2.115 | 31/64 | 92.4% | 35/64 |
| 3→7 | 103k | -0.181 | 1.552 | 25/64 | 90.6% | 30/64 |
| 3→7 | 110k | -0.172 | 0.456 | 12/64 | 90.4% | 27/64 |

原权重继续到 110k 后，3→5 碰撞从 100k 的 7/64 降至 4/64，3→7 从 31/64 降至 12/64；对应到达率分别从 93.1% 降至 91.6%、从 92.4% 降至 90.4%。3→3 的 103k 为 0/64 碰撞，110k 则为 1/64，因此安全改善并非各规模单调。续训支持“更长训练可降低这批场景的碰撞”，但存在任务到达率代价；这仍是**一个训练 seed 的续训结果**，不是从头训练 110k 的独立重复，也没有证明其安全性全面优于原 DGPPO。

103k 逐轨迹数据：[原权重 3→3](../../runs/MPESpread/eval-n3-comp-local-w10-103k.json)、[原权重 3→5](../../runs/MPESpread/eval-n5-comp-local-w10-103k.json)、[原权重 3→7](../../runs/MPESpread/eval-n7-comp-local-w10-103k.json)；110k 逐轨迹数据：[3→3](../../runs/MPESpread/eval-n3-comp-local-w10-110k.json)、[3→5](../../runs/MPESpread/eval-n5-comp-local-w10-110k.json)、[3→7](../../runs/MPESpread/eval-n7-comp-local-w10-110k.json)。

## MPETarget 3→3：三个训练 seed 的 100k 对照

两种方法均从头训练 100k update，使用完整 `100001` checkpoint；每个训练 seed 在评估 seed 1234 的同一批 64 条确定性轨迹上测试。到达率按**每个 agent 到自己对应的目标**曾进入 0.05 范围统计，不采用上文 MPESpread 的任意目标覆盖定义。`reward`、`cost` 和碰撞轨迹的计算方式与上文相同。

| 训练 seed | 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全员到达 ↑ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | DGPPO | -0.373 | 0.348 | 6/64 | 87.0% | 44/64 |
| 0 | 局部补偿 | -0.189 | 0.351 | 9/64 | 99.5% | 63/64 |
| 1 | DGPPO | -0.227 | 0.337 | 5/64 | 99.0% | 62/64 |
| 1 | 局部补偿 | -0.209 | 1.086 | 7/64 | 99.5% | 63/64 |
| 2 | DGPPO | -0.241 | 0.198 | 4/64 | 97.4% | 59/64 |
| 2 | 局部补偿 | -0.190 | 0.256 | 6/64 | 99.5% | 63/64 |

三个训练 seed 中，局部补偿版的 reward 和到达率都更高，全员到达合计 189/192 对 165/192；但碰撞轨迹也都更多，合计 22/192 对 15/192，平均 cost 分别为 0.564 和 0.294。seed 1 局部补偿版的平均 cost 受第 24 号轨迹的 50.60 主导（64 条总 cost 69.50），不能把该均值差解读成所有场景普遍更危险。三个训练 seed 重复使用同一批 64 个评估场景，192 条结果不能当作 192 个独立初始场景。逐轨迹数据：seed 0 [DGPPO](../../runs/MPETarget/eval-n3-dgppo-seed0-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n3-compositional_local_dgppo-seed0-100k-64.json)；seed 1 [DGPPO](../../runs/MPETarget/eval-n3-dgppo-seed1-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n3-compositional_local_dgppo-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPETarget/eval-n3-dgppo-seed2-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n3-compositional_local_dgppo-seed2-100k-64.json)。

### MPETarget 3→5 与 3→7：三个训练 seed 的零样本泛化

使用上述 3-agent 100k（`100001`）checkpoint，在固定面积 1.5、3 障碍物下直接评估 5 agent 与 7 agent，评估口径与 3→3 相同（64 条配对确定性场景，eval seed 1234）。

| 规模 | 训练 seed | 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | agent 全轨迹安全率 ↑ | 到达率 ↑ | 全员到达 ↑ | 无碰撞全员到达 ↑ |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 3→5 | 0 | DGPPO | -0.464 | **1.372** | **13/64** | **93.4%** | 81.2% | 25/64 | 23/64 |
| 3→5 | 0 | 局部补偿 | **-0.208** | 1.618 | 29/64 | 84.1% | **99.7%** | **63/64** | **34/64** |
| 3→5 | 1 | DGPPO | -0.281 | **0.920** | **17/64** | **92.5%** | **96.9%** | **54/64** | **37/64** |
| 3→5 | 1 | 局部补偿 | **-0.255** | 1.666 | 24/64 | 88.4% | 96.2% | 53/64 | 35/64 |
| 3→5 | 2 | DGPPO | -0.289 | **1.014** | **16/64** | **90.3%** | 97.8% | 57/64 | **45/64** |
| 3→5 | 2 | 局部补偿 | **-0.195** | 1.365 | 24/64 | 86.2% | **98.8%** | **61/64** | 38/64 |
| **3→5** | **三 seed 平均 / 合计** | **DGPPO** | **-0.345** | **1.102** | **46/192** | **92.1%** | **92.0%** | **136/192** | **105/192** |
| **3→5** | **三 seed 平均 / 合计** | **局部补偿** | **-0.219** | **1.549** | **77/192** | **86.3%** | **98.2%** | **177/192** | **107/192** |
| 3→7 | 0 | DGPPO | -0.532 | 4.549 | **37/64** | **84.8%** | 73.2% | 5/64 | 1/64 |
| 3→7 | 0 | 局部补偿 | **-0.230** | **3.727** | 48/64 | 76.8% | **98.9%** | **59/64** | **15/64** |
| 3→7 | 1 | DGPPO | -0.326 | **1.978** | **28/64** | **88.8%** | 94.2% | 41/64 | **25/64** |
| 3→7 | 1 | 局部补偿 | **-0.277** | 4.547 | 40/64 | 79.0% | **96.0%** | **48/64** | 19/64 |
| 3→7 | 2 | DGPPO | -0.349 | **3.071** | **36/64** | **80.8%** | 91.5% | 38/64 | **18/64** |
| 3→7 | 2 | 局部补偿 | **-0.201** | 3.302 | 48/64 | 75.0% | **98.4%** | **58/64** | 16/64 |
| **3→7** | **三 seed 平均 / 合计** | **DGPPO** | **-0.402** | **3.199** | **101/192** | **84.8%** | **86.3%** | **84/192** | **44/192** |
| **3→7** | **三 seed 平均 / 合计** | **局部补偿** | **-0.236** | **3.859** | **136/192** | **76.9%** | **97.8%** | **165/192** | **50/192** |

MPETarget 的跨规模迁移呈现出与 MPESpread 一致的“高任务完成、低安全性”权衡，但任务幅度更突出：在 3→5 和 3→7 上，局部补偿版的平均 reward 和全员到达大幅领先（3→7 全员到达合计 165/192 对 84/192，近乎翻倍；到达率 97.8% 对 86.3%）。同时，局部补偿版在两种规模的全部三个 seed 上碰撞轨迹均更多（3→5 为 77/192 对 46/192，3→7 为 136/192 对 101/192），agent 全轨迹安全率分别低约 5.8 和 7.9 个百分点。因此，无碰撞全员到达合计仅微弱领先（3→5 为 107 对 105，3→7 为 50 对 44），且该合计领先由任务完成较低的 DGPPO seed 0 对照贡献；seed 1、2 的无碰撞全员到达均为 DGPPO 更高。这些评估本身不能判定 seed 0 表现较低的训练原因。

逐轨迹数据（3→5）：seed 0 [DGPPO](../../runs/MPETarget/eval-n5-dgppo-train3-seed0-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n5-compositional_local_dgppo-train3-seed0-100k-64.json)；seed 1 [DGPPO](../../runs/MPETarget/eval-n5-dgppo-train3-seed1-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n5-compositional_local_dgppo-train3-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPETarget/eval-n5-dgppo-train3-seed2-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n5-compositional_local_dgppo-train3-seed2-100k-64.json)。逐轨迹数据（3→7）：seed 0 [DGPPO](../../runs/MPETarget/eval-n7-dgppo-train3-seed0-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n7-compositional_local_dgppo-train3-seed0-100k-64.json)；seed 1 [DGPPO](../../runs/MPETarget/eval-n7-dgppo-train3-seed1-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n7-compositional_local_dgppo-train3-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPETarget/eval-n7-dgppo-train3-seed2-100k-64.json)、[局部补偿](../../runs/MPETarget/eval-n7-compositional_local_dgppo-train3-seed2-100k-64.json)。

## MPELine 3→3：三个训练 seed 的对照

两种方法均从头训练 100k update，seed 0 的 `72000` 与三个 seed 的最终 `100001` checkpoint 齐全；评估使用 seed 1234 的同一批 64 条确定性轨迹，每条 128 步。任务指标是**最后一步**的 3 个队形目标中，有任意 agent 进入各目标 0.05 范围的比例；“整条队形完成”指最后一步三个目标均覆盖。它与 MPETarget 的轨迹内曾到达口径不同。

| 训练 seed | 方法 | checkpoint | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 最终目标覆盖 ↑ | 整条队形完成 ↑ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | DGPPO | 72k | -0.092 | 0.223 | 7/64 | 99.0% | 62/64 |
| 0 | 局部补偿 | 72k | -0.081 | 0.528 | 13/64 | 99.5% | 63/64 |
| 0 | DGPPO | 100k | -0.195 | 0.387 | 5/64 | 88.0% | 49/64 |
| 0 | 局部补偿 | 100k | -0.351 | 0.460 | 3/64 | 15.1% | 0/64 |
| 1 | DGPPO | 100k | -0.241 | 0.599 | 9/64 | 64.6% | 24/64 |
| 1 | 局部补偿 | 100k | -0.127 | 0.625 | 7/64 | 97.4% | 61/64 |
| 2 | DGPPO | 100k | -0.093 | 0.388 | 5/64 | 99.5% | 63/64 |
| 2 | 局部补偿 | 100k | -0.209 | 0.552 | 7/64 | 88.0% | 51/64 |

100k 时局部补偿版仅在 seed 1 的任务指标更好；seed 0、2 均更差。三个训练 seed 平均的 reward 为 -0.229 对 -0.176，最终目标覆盖率为 66.8% 对 84.0%，整条队形完成合计 112/192 对 136/192（顺序均为局部补偿版、DGPPO）。局部补偿版平均 cost 在每个 seed 都更高；碰撞轨迹合计 17/192 对 19/192，但 seed 2 的碰撞反而更多，不能据此认定安全性能稳定改善。三个训练 seed 重复使用同一批 64 个初始场景，192 条结果不能视为 192 个独立场景。seed 0 的 72k 时两种方法都基本学会队形；局部补偿版的最终目标覆盖率随后从 99.5% 降至 15.1%。训练期间固定 32 条场景的 eval reward 与训练 reward 均在约 73k 开始下降，局部补偿版策略熵同时突升，而任务门控仍约 99.5% 开启；提前停在 72k 虽可恢复任务表现，也会牺牲安全表现。这种后期突降并未在 seed 1 重现，不能据此认定跨 seed 的单一失效机制。逐轨迹数据：seed 0 的 72k [DGPPO](../../runs/MPELine/eval-n3-dgppo-seed0-72k-64.json)、[局部补偿](../../runs/MPELine/eval-n3-compositional_local_dgppo-seed0-72k-64.json)；seed 0 的 100k [DGPPO](../../runs/MPELine/eval-n3-dgppo-seed0-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n3-compositional_local_dgppo-seed0-100k-64.json)；seed 1 的 100k [DGPPO](../../runs/MPELine/eval-n3-dgppo-seed1-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n3-compositional_local_dgppo-seed1-100k-64.json)；seed 2 的 100k [DGPPO](../../runs/MPELine/eval-n3-dgppo-seed2-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n3-compositional_local_dgppo-seed2-100k-64.json)。

## MPEFormation 3→3：三个训练 seed 的 100k 对照

两种方法均从头训练 100k update，完整 `100001` checkpoint 齐全；使用评估 seed 1234 的同一批 64 条确定性轨迹，每条 128 步。最终目标覆盖率指最后一步三个编队目标中，有任意 agent 距离各目标不超过 0.05 的比例；完整编队指三个目标全部覆盖。

| 训练 seed | 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 最终目标覆盖 ↑ | 完整编队 ↑ |
|---:|---|---:|---:|---:|---:|---:|
| 0 | DGPPO | -0.096 | 0.157 | 5/64 | 100% | 64/64 |
| 0 | 局部补偿 | -0.118 | 0 | 0/64 | 100% | 64/64 |
| 1 | DGPPO | -0.103 | 0.080 | 2/64 | 99.0% | 62/64 |
| 1 | 局部补偿 | -0.129 | 0.255 | 6/64 | 98.4% | 62/64 |
| 2 | DGPPO | -0.100 | 0.056 | 3/64 | 99.5% | 63/64 |
| 2 | 局部补偿 | -0.104 | 0.249 | 5/64 | 99.5% | 63/64 |

三个训练 seed 的完整编队数逐 seed 均打平，合计均为 189/192；局部补偿版的 reward 则逐 seed 均更低，三 seed 均值为 -0.117 对 -0.100。局部补偿版仅在 seed 0 消除了这批场景的碰撞，seed 1、2 的 cost 和碰撞轨迹均更高；合计碰撞为 11/192 对 10/192，平均 cost 为 0.168 对 0.097（顺序均为局部补偿版、DGPPO）。最终目标覆盖率接近饱和，均值为 99.3% 对 99.5%，不能单靠它区分任务过程表现。当前结果不支持稳定的任务或安全优势。三个训练 seed 重复使用同一批 64 个初始场景，192 条结果不能视为 192 个独立场景。逐轨迹数据：seed 0 [DGPPO](../../runs/MPEFormation/eval-n3-dgppo-seed0-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n3-compositional_local_dgppo-seed0-100k-64.json)；seed 1 [DGPPO](../../runs/MPEFormation/eval-n3-dgppo-seed1-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n3-compositional_local_dgppo-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPEFormation/eval-n3-dgppo-seed2-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n3-compositional_local_dgppo-seed2-100k-64.json)。

## MPELine 与 MPEFormation 的 3→5 / 3→7 零样本迁移（本批均未完成完整队形）

对上述 MPELine 和 MPEFormation 三个训练 seed 的 3-agent 100k 策略直接执行 3→5 与 3→7 评估（固定面积 1.5、3 障碍物、eval seed 1234、64 条配对场景），两种方法均无法完成目标队形（整条队形 / 完整编队全部为 **0/192**），且均伴随严重挤碰：

| 环境 | 规模 | 方法（三 seed 平均 / 合计） | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | agent 全轨迹安全率 ↑ | 最终目标覆盖 ↑ | 完整队形 ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| MPELine | 3→5 | DGPPO | -0.314 | 24.671 | 150/192 | 58.6% | 49.4% | 0/192 |
| MPELine | 3→5 | 局部补偿 | -0.350 | 15.596 | 112/192 | 67.6% | 29.0% | 0/192 |
| MPELine | 3→7 | DGPPO | -0.378 | 29.840 | 172/192 | 52.2% | 14.5% | 0/192 |
| MPELine | 3→7 | 局部补偿 | -0.376 | 21.309 | 143/192 | 64.6% | 10.6% | 0/192 |
| MPEFormation | 3→5 | DGPPO | -0.428 | 14.649 | 176/192 | 54.8% | 18.3% | 0/192 |
| MPEFormation | 3→5 | 局部补偿 | -0.426 | 11.992 | 162/192 | 59.1% | 16.5% | 0/192 |
| MPEFormation | 3→7 | DGPPO | -0.415 | 37.397 | 192/192 | 28.1% | 10.9% | 0/192 |
| MPEFormation | 3→7 | 局部补偿 | -0.413 | 28.596 | 189/192 | 31.8% | 9.0% | 0/192 |

代码可确认，这两类迁移同时改变了目标几何，不能仅解释为增加了智能体密度：

- `MPELine` 观测图提供 2 个端点 landmark，目标点由环境另行生成；`num_agents > 3` 时，`landmark2goal` 从不含端点的等分规则变为包含端点的规则，reset 的端点采样规则也改变。这可能造成目标布局与初始场景分布的迁移失配，但现有评估不能证明策略内部只学到了原 3 个位置。局部补偿 seed 0 的 3→5 cost 较低（1.100）、最终覆盖也低（9.7%）；没有运动量记录，不能据此认定策略不移动或已经停滞。
- `MPEFormation` 观测图提供 1 个中心 landmark，目标点由 `landmark2goal` 按智能体数量生成；从 3-agent 的三角形目标变为五边形或七边形目标，也改变了任务几何。该变化是可能的迁移困难来源，不能仅凭这些汇总数据断言策略向同一批位置聚集是唯一失败原因。

因此，这批结果保留为负面的跨规模评估证据：两种方法均未完成完整队形，局部补偿在部分安全指标上的数值改善同时伴随较低的目标覆盖。它们不足以建立普遍的迁移优势，也不构成对组合安全条件的反例。不同规模分别训练的比较属于另一项实验，本轮不据此扩展训练。

MPELine 逐轨迹数据：3→5 seed 0 [DGPPO](../../runs/MPELine/eval-n5-dgppo-train3-seed0-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n5-compositional_local_dgppo-train3-seed0-100k-64.json)，seed 1 [DGPPO](../../runs/MPELine/eval-n5-dgppo-train3-seed1-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n5-compositional_local_dgppo-train3-seed1-100k-64.json)，seed 2 [DGPPO](../../runs/MPELine/eval-n5-dgppo-train3-seed2-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n5-compositional_local_dgppo-train3-seed2-100k-64.json)；3→7 seed 0 [DGPPO](../../runs/MPELine/eval-n7-dgppo-train3-seed0-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n7-compositional_local_dgppo-train3-seed0-100k-64.json)，seed 1 [DGPPO](../../runs/MPELine/eval-n7-dgppo-train3-seed1-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n7-compositional_local_dgppo-train3-seed1-100k-64.json)，seed 2 [DGPPO](../../runs/MPELine/eval-n7-dgppo-train3-seed2-100k-64.json)、[局部补偿](../../runs/MPELine/eval-n7-compositional_local_dgppo-train3-seed2-100k-64.json)。

MPEFormation 逐轨迹数据：3→5 seed 0 [DGPPO](../../runs/MPEFormation/eval-n5-dgppo-train3-seed0-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n5-compositional_local_dgppo-train3-seed0-100k-64.json)，seed 1 [DGPPO](../../runs/MPEFormation/eval-n5-dgppo-train3-seed1-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n5-compositional_local_dgppo-train3-seed1-100k-64.json)，seed 2 [DGPPO](../../runs/MPEFormation/eval-n5-dgppo-train3-seed2-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n5-compositional_local_dgppo-train3-seed2-100k-64.json)；3→7 seed 0 [DGPPO](../../runs/MPEFormation/eval-n7-dgppo-train3-seed0-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n7-compositional_local_dgppo-train3-seed0-100k-64.json)，seed 1 [DGPPO](../../runs/MPEFormation/eval-n7-dgppo-train3-seed1-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n7-compositional_local_dgppo-train3-seed1-100k-64.json)，seed 2 [DGPPO](../../runs/MPEFormation/eval-n7-dgppo-train3-seed2-100k-64.json)、[局部补偿](../../runs/MPEFormation/eval-n7-compositional_local_dgppo-train3-seed2-100k-64.json)。

## 对照口径与证据边界

[DGPPO 论文第 5 节](https://arxiv.org/html/2502.03640)使用累计任务代价和全轨迹安全的智能体比例。这里的 `cost` 衡量安全违规强度，碰撞率按整条轨迹计。本文的 [MPESpread](environment-transform/mpe-environment-provenance.md) 与论文中的 LiDAR Spread 是不同环境。

到达率变化本身无法证明空间补偿解除了停滞。要检验这一机制，需要在相同初始条件下找到原局部判据拒绝、Compose 允许的可执行动作，并同时核对实际动作、补偿残差、到达和碰撞。历史阴性结果见[尝试记录](failed-attempts/README.md)。
