# MPE：局部补偿方案的实验结果

## 本地训练产物索引

`runs/*/eval-*.json` 保存可入库的逐轨迹评估；`logs/` 保存未入库的训练指标和可续训 checkpoint。主实验按**训练**智能体数、环境、算法组织为 `logs/n<人数>/<环境>/<算法>/<原始 run ID>/`；消融和续训分别放在 `logs/ablation/`、`logs/continuations/`。3→5、3→7 是评估规模变化，不另存训练权重。

| 实验 | 权重目录 | 用途 |
|---|---|---|
| MPESpread 3-agent 主对照 | `logs/n3/MPESpread/{dgppo,compositional_local_dgppo}/` | 两种方法各显示 seed 0、1、2；DGPPO seed 0 是指向 `runs/MPESpread/dgppo/` 中原版权重的链接 |
| MPESpread 5-agent 主对照 | `logs/n5/MPESpread/{dgppo,compositional_local_dgppo}/` | 三 seed；局部补偿 seed 2 的 39k 原段与 GPU 3 续训段须配套保留 |
| MPESpread 7-agent 主对照 | `logs/n7/MPESpread/{dgppo,compositional_local_dgppo}/` | 两种方法各自的中断前段及续训到 100k 的后段 |
| 其他 MPE 主对照 | `logs/n3/{MPETarget,MPELine,MPEFormation}/{dgppo,compositional_local_dgppo}/` | Target、Line、Formation 的配对训练 |
| 30k 机制消融 | `logs/ablation/n3/MPESpread/compositional_penalty_dgppo/` | 仅保留“只改补偿惩罚”的直接消融；其他早期方案只保留 `runs/` 中的评估 JSON |
| 100k 后续训 | `logs/continuations/n3/MPESpread/compositional_local_dgppo/` | 103k 两种权重和 110k 原权重的续训 run，按原始 run ID 区分 |

局部补偿 seed 0 的主实验 100k run 为 `seed0_1201013322_XJMO`；原 30k run 已清理，其完整续训起点保存在该 100k run 的 `models/30001/`。续训目录中，`seed0_1201142250_CGRW` 是原权重 103k，`seed0_1201142245_AEZP` 是高权重 103k，`seed0_1202102118_CZYU` 是原权重 110k。

`logs/control/m3w/` 是监控会话的完成标记。Formation seed 2 的两组评估已完成，三个 seed 的主实验 run 均已位于 `logs/n3/MPEFormation/`；旧 `logs/formation3/` 仍有目录残留，不作为主实验入口。另行评审但未证实安全收益的边界 critic 短验证已从 `logs/` 清理。

旧 `compose_dgppo`、共享惩罚 `compositional_dgppo`、前期门控放宽 `compositional_warmup_dgppo` 的训练目录已清理，只保留 `runs/MPESpread/` 下的评估 JSON 供追溯。正式多 seed 主对照的周期性 checkpoint 暂予保留，以便复核中途训练表现。

## MPESpread 评估口径

评估均使用 seed 1234；每种规模各有 64 条确定性轨迹，同规模的两种方法使用配对初始场景，每条最多 128 步。`reward` 越高越好；`cost` 是每步所有 agent 和安全通道的最大正 cost，沿轨迹求和后再取轨迹均值。碰撞轨迹指至少有一步正 cost；**到达率**按目标统计，指每个目标在轨迹中曾有任意 agent 进入其 0.05 范围的比例，**全部目标到达**指所有目标均满足此条件，均不要求同一时刻覆盖。这不是逐 agent 到达率。3→3 与 5→5 对照均覆盖训练 seed 0、1、2；3→5、3→7 迁移和 7→7 从头训练对照仍只覆盖训练 seed 0。

## 100k：当前方案与原版同场景对照

| 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达轨迹 ↑ |
|---|---:|---:|---:|---:|---:|
| 原 DGPPO | -0.257 | 0 | 0/64 | 92.2% | 49/64 |
| **局部补偿 `compositional_local_dgppo`** | **-0.156** | 0.230 | 2/64 | **95.8%** | **57/64** |
| 旧共享惩罚 `compositional_dgppo` | -0.409 | 0.185 | 2/64 | 43.2% | 5/64 |

三者均取最终 `100001` checkpoint；原 DGPPO 的 checkpoint 名为 `latest`。局部补偿版从包含优化器和随机数状态的 `30001` checkpoint 续训至 100k；当前保留的训练指标覆盖 30001–100000 update。新方案在该批场景的任务指标优于原版及旧共享惩罚版，但原 DGPPO **没有碰撞**，安全指标仍是更好的。局部补偿版的 2 条碰撞轨迹中，一条占其总 cost 的绝大部分，因此平均 cost 对严重碰撞敏感。固定样本上惩罚不增的理论性质没有转化成训练后策略的物理安全优势。

逐轨迹数据：[原 DGPPO](../../runs/MPESpread/eval-n3-dgppo-100k-final-64.json)、[局部补偿](../../runs/MPESpread/eval-n3-compositional-local-100k-final-64.json)、[旧共享惩罚](../../runs/MPESpread/eval-n3-compositional-100k-final-64.json)。局部补偿版续训指标在本地 `logs/n3/MPESpread/compositional_local_dgppo/seed0_1201013322_XJMO/training_metrics.jsonl`。

### 3→3：三个训练 seed 的 100k 对照

两种方法均为 3 agent、3 障碍物、同一训练预算；seed 1、2 均使用完整 `100001` checkpoint，每个训练 seed 在相同的 64 条评估场景上测试。seed 0 沿用上表结果；其中局部补偿版从完整的 30k checkpoint 续训至 100k，原 DGPPO 的最终 checkpoint 名为 `latest`。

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

局部补偿版在三个训练 seed 上的 reward 和到达率均较高，但到达率优势从 seed 0 的 3.6 个百分点降至 seed 2 的 0.5 个百分点。安全表现不一致：seed 1 的碰撞及 cost 低于 DGPPO，seed 0、2 则更高。三 seed 合计的碰撞轨迹为 6/192 对 3/192；192 条包含同一批 64 个初始场景在不同训练 seed 下的重复评估，不能当作 192 个独立场景。逐轨迹数据：seed 1 [DGPPO](../../runs/MPESpread/eval-n3-dgppo-seed1-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n3-compositional_local_dgppo-seed1-100k-64.json)；seed 2 [DGPPO](../../runs/MPESpread/eval-n3-dgppo-seed2-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n3-compositional_local_dgppo-seed2-100k-64.json)。

## 3→5：现有 100k 策略的零样本泛化

原 DGPPO 与局部补偿版使用上述最终 checkpoint，在 5 agent、3 障碍物、面积 1.5 的 MPESpread 环境中评估；两者使用 seed 1234 的相同 64 个初始场景、相同的确定性评估流程。未进行 5-agent 训练。训练时 3-agent 场地面积也是 1.5，因此此处同时增加了智能体密度，与论文附录 C.8 保持密度的 8→512 泛化测试口径不同。

| 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达轨迹 ↑ |
|---|---:|---:|---:|---:|---:|
| 原 DGPPO | -0.256 | **0.251** | **4/64** | 90.6% | 38/64 |
| **局部补偿** | **-0.161** | 0.414 | 7/64 | **93.1%** | **47/64** |

任务优势在 3→5 仍存在：局部补偿的平均 reward 高 0.096，全部目标到达多 9/64；但平均 cost 高 0.164，碰撞轨迹多 3/64。两者的碰撞轨迹在编号 20、30、47 上重合；局部补偿另在 9、15、32、33 碰撞，原 DGPPO 另在 2 碰撞。增加智能体后两者安全指标都比各自 3→3 结果变差，不能只用任务收益概括泛化表现。这些是同一批评估场景的结果，尚不反映训练随机种子差异。

逐轨迹数据：[原 DGPPO](../../runs/MPESpread/eval-n5-dgppo-100k-final-64.json)、[局部补偿](../../runs/MPESpread/eval-n5-compositional-local-100k-final-64.json)。

## 3→7：同一策略的零样本泛化

在 7 agent、3 障碍物、面积 1.5 的环境中，沿用上述 3-agent 最终 checkpoint；评估 seed、64 条初始场景、128 步和到达判定均与 3→5 相同。

| 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达轨迹 ↑ |
|---|---:|---:|---:|---:|---:|
| 原 DGPPO | -0.259 | **0.621** | **10/64** | 87.5% | 22/64 |
| 局部补偿 | **-0.172** | 2.115 | 31/64 | **92.4%** | **35/64** |

局部补偿版的到达率仍高 4.9 个百分点，但碰撞轨迹多 21/64，平均 cost 约为原版的 3.4 倍。随评估 agent 从 3 增至 7，两种方法的全部目标到达数均下降，局部补偿版的安全退化更明显。这是固定面积下的更高密度测试，仅覆盖一个训练 seed。逐轨迹数据：[原 DGPPO](../../runs/MPESpread/eval-n7-dgppo-train3-100k-seed1234-64.json)、[局部补偿](../../runs/MPESpread/eval-n7-compositional-local-train3-100k-seed1234-64.json)。

## 5→5：从头训练 100k 的同预算对照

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

## 7→7：从头训练 100k 的同预算对照

两种方法均在 7 agent、3 障碍物、面积 1.5 的 MPESpread 上以 seed 0 训练至 100k update，并使用完整 `100001` checkpoint。DGPPO 从 69k、局部补偿版从 71k 的完整 checkpoint 接续；64 条评估轨迹使用相同初始场景。这与上面的 **3→7 零样本迁移**是不同的训练策略。

| 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达 ↑ |
|---|---:|---:|---:|---:|---:|
| DGPPO | **-0.294** | 1.310 | 4/64 | **70.1%** | **5/64** |
| 局部补偿 | -0.394 | **0.239** | **3/64** | 52.5% | 0/64 |

局部补偿版的平均 cost 低 1.071，碰撞轨迹少 1 条；但到达率低 17.6 个百分点，全部目标到达少 5 条，reward 也更低。这个单 seed 的 7→7 结果显示了安全与任务的反向权衡，不能据此断言多 seed 趋势。逐轨迹数据：[DGPPO](../../runs/MPESpread/eval-n7-dgppo-train7-seed0-100k-64.json)、[局部补偿](../../runs/MPESpread/eval-n7-compositional_local_dgppo-train7-seed0-100k-64.json)。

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

## 100k 后续训：权重筛选与原权重至 110k

从局部补偿版完整训练的 `100001` checkpoint（含优化器与随机状态）分出两路，各续训 3000 update：保留原 `cbf_weight=1.0`，或提高至 `1.5`。原 100k 调度在这一阶段的实际权重分别为 4 和 6。随后从**原权重**的 `103001` 完整 checkpoint 继续训至 `110001`，总计 110k update。以下均为训练 seed 0、评估 seed 1234 的同一批 64 条确定性轨迹；3→5、3→7 是直接迁移评估。

| 评估规模 | checkpoint / 续训权重 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达 ↑ |
|---|---|---:|---:|---:|---:|---:|
| 3→3 | 原 100k | -0.156 | 0.230 | 2/64 | 95.8% | 57/64 |
| 3→3 | 103k / 原权重 | -0.157 | 0 | 0/64 | 96.4% | 57/64 |
| 3→3 | 103k / 高权重 | -0.161 | 0.040 | 2/64 | 95.3% | 55/64 |
| 3→3 | 110k / 原权重 | -0.161 | 0.035 | 1/64 | 96.4% | 57/64 |
| 3→5 | 原 100k | -0.161 | 0.414 | 7/64 | 93.1% | 47/64 |
| 3→5 | 103k / 原权重 | -0.177 | 0.299 | 8/64 | 95.0% | 48/64 |
| 3→5 | 103k / 高权重 | -0.174 | 0.663 | 8/64 | 93.4% | 44/64 |
| 3→5 | 110k / 原权重 | -0.168 | 0.197 | 4/64 | 91.6% | 40/64 |
| 3→7 | 原 100k | -0.172 | 2.115 | 31/64 | 92.4% | 35/64 |
| 3→7 | 103k / 原权重 | -0.181 | 1.552 | 25/64 | 90.6% | 30/64 |
| 3→7 | 110k / 原权重 | -0.172 | 0.456 | 12/64 | 90.4% | 27/64 |

3k 筛选时，提高安全权重没有比同预算原权重更安全：3→3 碰撞为 2/64 对 0/64，3→5 均为 8/64，而高权重的 3→5 平均 cost 更高、到达更少。原权重继续到 110k 后，3→5 碰撞从 100k 的 7/64 降至 4/64，3→7 从 31/64 降至 12/64；对应到达率分别从 93.1% 降至 91.6%、从 92.4% 降至 90.4%。3→3 的 103k 为 0/64 碰撞，110k 则为 1/64，因此安全改善并非各规模单调。续训支持“更长训练可降低这批场景的碰撞”，但存在任务到达率代价；这仍是**一个训练 seed 的续训结果**，不是从头训练 110k 的独立重复，也没有证明其安全性全面优于原 DGPPO。

103k 逐轨迹数据：[原权重 3→3](../../runs/MPESpread/eval-n3-comp-local-w10-103k.json)、[高权重 3→3](../../runs/MPESpread/eval-n3-comp-local-w15-103k.json)、[原权重 3→5](../../runs/MPESpread/eval-n5-comp-local-w10-103k.json)、[高权重 3→5](../../runs/MPESpread/eval-n5-comp-local-w15-103k.json)、[原权重 3→7](../../runs/MPESpread/eval-n7-comp-local-w10-103k.json)；110k 逐轨迹数据：[3→3](../../runs/MPESpread/eval-n3-comp-local-w10-110k.json)、[3→5](../../runs/MPESpread/eval-n5-comp-local-w10-110k.json)、[3→7](../../runs/MPESpread/eval-n7-comp-local-w10-110k.json)。

## 30k：短程机制对照与旧设计

当前方法中的补偿门控与补偿惩罚由同一局部补偿量定义，作为**一个完整改进**提出；仅改惩罚版是拆开其中一部分以检查机制的诊断性消融，不是另一个独立方法贡献。旧共享惩罚与旧前期门控放宽是已退出的设计，不属于当前方法的组成模块。四者均为 3 agent、3 障碍物、训练 seed 0，安全权重仍按 100k 日程调度，并在评估 seed 1234 的同一批 64 条确定性 3→3 轨迹上比较。仅改惩罚版保留 DGPPO 原逐 agent 任务门控，只使用局部补偿后的安全惩罚；完整局部补偿版同时使用补偿后的任务门控和安全惩罚。

| 方法 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | 到达率 ↑ | 全部目标到达轨迹 ↑ |
|---|---:|---:|---:|---:|---:|
| **局部补偿** | **-0.355** | 1.504 | 14/64 | **72.4%** | **24/64** |
| 仅改局部惩罚 | -0.470 | **0.840** | **5/64** | 28.6% | 2/64 |
| 旧共享惩罚 | -0.525 | 1.013 | 14/64 | 26.0% | 0/64 |
| 旧前期门控放宽 | -0.539 | 1.632 | 9/64 | 26.0% | 2/64 |

仅改惩罚版比完整局部补偿版少 9 条碰撞轨迹、平均安全 cost 低 0.664，但全部目标到达少 22/64。保留原任务门控时，补偿惩罚单独使用没有恢复任务表现；本次短程单 seed 消融支持“任务门控变化是任务收益的重要来源”，也显示了安全代价，尚不能证明多 seed 或 100k 时保持相同趋势。前期门控放宽只改变联合不可行样本的任务优势系数，未修复任务表现，因此不作为当前方法。评估当时仅改惩罚版使用 `30001` checkpoint，其余使用 `30000`；完整局部补偿版的 `30001` 续训起点已并入 100k run，早期 30k run 和 warmup run 已清理。逐轨迹数据：[局部补偿](../../runs/MPESpread/eval-n3-compositional-local-30k-reach.json)、[仅改局部惩罚](../../runs/MPESpread/eval-n3-compositional-penalty-30k.json)、[旧共享惩罚](../../runs/MPESpread/eval-n3-compositional-30k.json)、[旧门控放宽](../../runs/MPESpread/eval-n3-warmup-30k.json)。

## 旧方法为何退出主方案

早期 `compose_dgppo` 与共享惩罚 `compositional_dgppo` 都用联合判据切换**所有** agent 的任务优势；后者还把同一个全局 penalty 广播给所有 agent，不能表示各智能体自己的安全责任。在旧共享惩罚版的 100k 训练中，奖励项参与的 agent-step 为 84.06%，而原 DGPPO 为 88.11%；10k–20k 时两者分别为 50.37% 和 92.48%。这些是样本参与率，**不是梯度范数**，只能辅助解释任务能力下降。此前 32 条轨迹的 3→3 / 3→5 比较和 3→10 试验覆盖的是旧方法，不能与上面的局部补偿 3→5 结果混同。[旧版诊断](../../runs/MPESpread/diagnostic-n3-compositional.json)与[旧版 3→5 结果](../../runs/MPESpread/eval-n5-compositional.json)供追溯。

## 下一步判别实验

补做 3-agent 训练 seed 1、2 的 3→5、3→7 直接迁移评估，以检查跨规模任务收益及安全代价是否稳定。要验证[理论中的补偿机制](compositional-dgcbf.md#1-有符号证书与组合条件)是否真正解除局部约束造成的任务停滞，还需构造可执行补偿动作存在、原逐局部残差条件拒绝该动作的配对场景；当前到达率变化本身不能证明这一机制。5→5 的 seed 0 两条高 cost 轨迹也值得单独诊断。

## 对照 DGPPO 论文：还需要什么证据

论文以**累计任务代价**和**全轨迹安全的 agent 比例**为主指标：3 个训练 seed、每个 seed 评估 32 个初始条件。主实验比较 InforMARL 的固定/调度惩罚、MAPPO-Lagrangian 与 DGPPO，在 LiDAR Target/Spread/Line/Bicycle、MuJoCo Transport、VMAS Transport2/Wheel 上检验任务与安全权衡（§5.1、图 3）；还比较训练曲线（图 4）、在 Line 中分别训练 3/5/7 agent（图 5）、改变 CBF 系数与约束权重、确定性/随机性 $V^h$ rollout 及是否学习 CBF（图 6）。附录另比较约束更新的耦合/解耦、基线的数据量，及 Target 中 8-agent 训练后至 512-agent 的**同密度**直接部署（§C.6、§C.8）。来源：[DGPPO 论文](https://arxiv.org/html/2502.03640)，§5、§C.6、§C.8。

我们现有的 **MPESpread 并非论文主实验中的 LiDAR Spread**；它是[原仓库另行提供的 MPE 场景](../../README.md#mpe)。上表的 `cost` 是**安全违规强度**，并非论文的累计任务代价；我们的“碰撞轨迹”是 **episode 级**，也不等于论文的 **agent 级**安全率。正式对照时应在同一评估批次分别报告任务 reward/累计任务代价、agent 全程安全率、碰撞轨迹率和到达率，避免混用名称。[论文指标定义](https://arxiv.org/html/2502.03640)，§5 开头。

| 优先级 | 我们需要做的实验 | 要检验的主张 |
|---|---|---|
| 汇报前 | 用现有 100k 的 MPESpread 3→3、3→5 配对结果展示任务与安全的真实权衡；并列展示上面的 30k “仅改局部惩罚”消融 | 任务收益是否伴随安全代价；局部任务门控改变是否与任务收益相关 |
| 下一步 | 在相同初始状态下构造“原逐 agent 约束拒绝、组合约束允许”的场景，记录接受动作、补偿残差、到达和碰撞 | 局部补偿是否**实际**缓解约束导致的停滞，而非仅相关的到达率提升 |
| 结论强化 | 用已有训练 seed 1、2 补做 3→5、3→7 迁移评估；再到论文主场景 LiDAR Spread 做 DGPPO 同预算对照 | 泛化收益及安全代价是否稳定，是否跨场景成立 |

论文附录 D 的 Target/GCBF+ 死锁图 15 证明的是 **DGPPO 对 GCBF+** 的长时域优化优势，不能作为我们相对 DGPPO 的局部补偿机制证据。[论文附录 D](https://arxiv.org/html/2502.03640)，图 15。
