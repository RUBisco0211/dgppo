# S1：恢复局部惩罚的短续训结果

> 定位更新：按用户要求保留原组合理论及补偿门控、补偿惩罚的完整设计，S1 作为诊断对照留存，不替换主线。下述数据和阴性结果不变。

> 同一训练 seed 0、同一完整 100001 checkpoint，各续训 499 update；原安全调度时域保持 100k。评估 seed 2468，每组 64 条配对场景。该筛选不支持多 seed 结论或物理安全保证。

| 规模 | 版本 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | agent 全轨迹安全率 ↑ | 全部目标到达 ↑ | 无碰撞全部到达 ↑ | 最大轨迹 cost ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3→3 | 100k 起点 | -0.1488 | 0.2684 | 6/64 | 96.4% | 58/64 | 53/64 | 10.962 |
| 3→3 | 旧版 +499 | -0.2042 | 0.3229 | 8/64 | 93.8% | 55/64 | 49/64 | 6.721 |
| 3→3 | S1 +499 | -0.1642 | 0.2359 | 5/64 | 97.4% | 53/64 | 49/64 | 4.331 |
| 3→7 | 100k 起点 | -0.1665 | 1.4504 | 21/64 | 91.5% | 33/64 | 24/64 | 29.293 |
| 3→7 | 旧版 +499 | -0.2337 | 2.6522 | 37/64 | 78.6% | 36/64 | 15/64 | 16.343 |
| 3→7 | S1 +499 | -0.1932 | 0.8293 | 19/64 | 91.3% | 34/64 | 25/64 | 10.603 |

## 配对场景变化

- 3→3：旧版有碰撞、S1 无碰撞 8 条；反向 5 条。旧版未安全完成、S1 安全完成 8 条；反向 8 条。
- 3→7：旧版有碰撞、S1 无碰撞 21 条；反向 3 条。旧版未安全完成、S1 安全完成 13 条；反向 3 条。

## 当前判断

S1 在这批 3→7 场景中降低了违规强度和长尾：相对起点 cost 从 1.4504 到 0.8293（约下降 42.8%），最大轨迹 cost 从 29.293 到 10.603；碰撞 21/64 到 19/64，安全完成 24/64 到 25/64。与同预算旧版比较，cost 为 0.8293 对 2.6522、碰撞 19/64 对 37/64、安全完成 25/64 对 15/64。

这不是全面改善：3→7 reward 比起点低，agent 全轨迹安全率略低；3→3 的安全完成从 53/64 降到 49/64，完整到达从 58/64 降到 53/64。当前信号支持保留 S1 作为机制诊断对照，不能宣称任务与所有安全指标均提升，更不能以单 seed 短续训宣布定型。同一组固定权重的 seed 1234 复核已完成，未增加训练或选择新 checkpoint，结果见下。

## 固定权重复核：seed 1234

候选 checkpoint 在 seed 2468 筛选后固定；不根据本批场景选择版本。seed 1234 是项目既有评估 seed，不能称为全项目未接触的最终测试集。各组仍为 64 条相同场景，均在 GPU 0 评估。

| 规模 | 版本 | reward ↑ | cost ↓ | 碰撞轨迹 ↓ | agent 全轨迹安全率 ↑ | 全部目标到达 ↑ | 无碰撞全部到达 ↑ | 最大轨迹 cost ↓ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3→3 | 100k 起点 | -0.1556 | 0.2298 | 2/64 | 98.4% | 57/64 | 55/64 | 14.203 |
| 3→3 | 旧版 +499 | -0.1938 | 0.0556 | 3/64 | 97.9% | 52/64 | 50/64 | 1.524 |
| 3→3 | S1 +499 | -0.1904 | 0.1775 | 2/64 | 98.4% | 55/64 | 53/64 | 6.120 |
| 3→7 | 100k 起点 | -0.1717 | 2.1402 | 29/64 | 85.9% | 37/64 | 20/64 | 15.726 |
| 3→7 | 旧版 +499 | -0.2394 | 3.4955 | 39/64 | 73.9% | 33/64 | 14/64 | 46.404 |
| 3→7 | S1 +499 | -0.1935 | 1.7289 | 25/64 | 88.4% | 34/64 | 20/64 | 24.607 |


### 配对场景变化

- 3→3：旧版有碰撞、S1 无碰撞 3 条；反向 2 条。旧版未安全完成、S1 安全完成 9 条；反向 6 条。
- 3→7：旧版有碰撞、S1 无碰撞 19 条；反向 5 条。旧版未安全完成、S1 安全完成 9 条；反向 3 条。


### 两批场景的合并判断

- 3→7 的平均 cost 在两批场景均低于起点：1.4504→0.8293（−42.8%），2.1402→1.7289（−19.2%）；碰撞分别 21→19、29→25。与同预算旧版比较，两批的 cost、碰撞、agent 安全率和安全完成数也均更好。这支持继续研究恢复局部惩罚。
- 不能说严重长尾稳定改善：seed 1234 的最大轨迹 cost 从起点 15.726 升到 24.607，虽然仍低于同预算旧版 46.404。第一批长尾改善未在第二批全面复现。
- 3→7 的安全完成分别 24→25、20→20；reward 分别 −0.1665→−0.1932、−0.1717→−0.1935。当前没有保住原任务收益的充分证据。3→3 的安全完成也分别 53→49、55→53，尽管平均 cost 两批均低于起点。
- 因此 S1 提供了恢复局部惩罚的机制诊断信号，但未取得安全与任务全面提升；两批评估场景也不等于两个独立训练 seed。它保留为对照，后续主线仍保留原补偿惩罚，并在其框架内定位任务损失与严重个例的来源。

## 工程验证和实施范围

独立工作树从 exp 51b3b11 建立，基础方法与外围设施来自 4413ef4。候选为 compositional_gate_dgppo，保留同一 Vh 与补偿任务门控，恢复原局部安全惩罚；没有环境、奖励、约束模型改动，没有额外风险网络。6 项数值检查和极小训练/恢复检查通过，disabled/offline W&B、视频、JSONL、checkpoint 和计数均验证。

本轮比较的两个 checkpoint 均为 100500，policy optimizer step 与 next_step 均为 100500，即相对 100001 各 499 次更新。旧版在中间 checkpoint 保存后受控中断，日志另含未纳入比较的后续更新。两路分别在 GPU 0、2 训练，最终均在 GPU 0 评估；起点和 RNG 恢复不等于跨 GPU 逐位一致。首轮仍有单 seed、数值差异和场景波动的限制。

S1 在自己采集的同一批训练样本上，平均惩罚为 0.00627，而旧公式反事实为 0.00358；恢复发生比例约 0.081%。这是训练信号确实改变的证据，不是安全改善的独立因果证明。

## 解读范围

应以同预算旧版而非历史 100k 碰撞数判断候选增量。任务完成沿用 MPESpread 原评估：每个目标在轨迹内曾被任意 agent 到达 0.05 范围，不要求同时覆盖；安全完成要求同一轨迹无碰撞且全部目标到达。
64 条开发场景、单训练 seed 的短续训存在随机波动；严重长尾需结合逐轨迹记录。若安全改善伴随任务损失，不能仅凭碰撞率下降宣称有效。阴性结果仅指导该版本的下一步，不否决整个组合框架。

逐轨迹数据已归档到本工作树 runs/MPESpread/，筛选文件以 eval-gate-s1-screen2468- 开头，复核文件以 eval-gate-s1-confirm1234- 开头；实际训练日志、checkpoint、候选实现和执行脚本仍位于独立验证工作树 /home/linminlei/.codex/worktrees/graph-validation/dgppo。原方法实现未被覆盖。

## 本轮数据


- [compositional_gate_dgppo-n3.json](../../runs/MPESpread/eval-gate-s1-screen2468-compositional_gate_dgppo-n3.json)
- [compositional_gate_dgppo-n7.json](../../runs/MPESpread/eval-gate-s1-screen2468-compositional_gate_dgppo-n7.json)
- [compositional_local_dgppo-n3.json](../../runs/MPESpread/eval-gate-s1-screen2468-compositional_local_dgppo-n3.json)
- [compositional_local_dgppo-n7.json](../../runs/MPESpread/eval-gate-s1-screen2468-compositional_local_dgppo-n7.json)
- [initial-n3.json](../../runs/MPESpread/eval-gate-s1-screen2468-initial-n3.json)
- [initial-n7.json](../../runs/MPESpread/eval-gate-s1-screen2468-initial-n7.json)

## 复核数据

- [compositional_gate_dgppo-n3.json](../../runs/MPESpread/eval-gate-s1-confirm1234-compositional_gate_dgppo-n3.json)
- [compositional_gate_dgppo-n7.json](../../runs/MPESpread/eval-gate-s1-confirm1234-compositional_gate_dgppo-n7.json)
- [compositional_local_dgppo-n3.json](../../runs/MPESpread/eval-gate-s1-confirm1234-compositional_local_dgppo-n3.json)
- [compositional_local_dgppo-n7.json](../../runs/MPESpread/eval-gate-s1-confirm1234-compositional_local_dgppo-n7.json)
- [initial-n3.json](../../runs/MPESpread/eval-gate-s1-confirm1234-initial-n3.json)
- [initial-n7.json](../../runs/MPESpread/eval-gate-s1-confirm1234-initial-n7.json)

[来源及验证记录](../../runs/MPESpread/gate-s1-screening-manifest.json)保存了起点、实现工作树、工程验证、实际比较预算与原始评估文件 SHA256。

该 manifest 通过 `.gitignore` 中的精确例外随 12 份评估 JSON 一并归档；其他本地运行产物仍按原规则忽略。其中 `screening.planned_manifest` 是原验证工作树执行目录中的历史相对路径，不是本归档的可移植入口；`preflight` 下的日志和媒体路径也相对于 `implementation_worktree`。复核归档数据应使用 `archive_sha256` 中的文件名与指纹。
