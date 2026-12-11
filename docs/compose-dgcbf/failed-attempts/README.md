# 已退出与未达目标的尝试

这里只保留简记，不再维护旧方案的详细计划和独立结果文档。失败、阴性消融、已否决和证据不足分别标明；它们不否定当前组合补偿理论。原始评估 JSON 与 Git 历史保留供追溯。

| 尝试 | 验证范围与主要结果 | 状态与结论 | 原始记录 |
|---|---|---|---|
| 联合门控 / 共享惩罚旧版 | Spread seed 0：共享惩罚版 100k 全部目标到达 5/64；当前局部补偿版为 57/64 | 已退出；任务表现不足，联合门控和共享惩罚不能代替当前逐 agent 设计 | [旧版 100k](../../../runs/MPESpread/eval-n3-compositional-100k-final-64.json)、[诊断](../../../runs/MPESpread/diagnostic-n3-compositional.json) |
| 门控放宽 warmup | Spread seed 0，30k 全部目标到达 2/64，当前完整补偿版同阶段为 24/64 | 已退出；仅放宽旧联合门控未恢复任务表现 | [warmup](../../../runs/MPESpread/eval-n3-warmup-30k-reach.json) |
| 仅改补偿惩罚 | Spread seed 0，约 30k：全部到达 2/64，完整补偿版 24/64；碰撞更少（5/64 对 14/64） | 阴性消融；单独改惩罚未保住任务收益，不作为独立改进。checkpoint 为 30001 对 30000，不能泛化为多 seed 结论 | [仅改惩罚](../../../runs/MPESpread/eval-n3-compositional-penalty-30k.json)、[完整补偿](../../../runs/MPESpread/eval-n3-compositional-local-30k-reach.json) |
| 103k 提高安全权重 | Spread seed 0，从 100k 各续训 3k：高权重 3→3 碰撞 2/64，原权重 0/64；3→5 均为 8/64，高权重 cost 更高且任务到达更少 | 本次筛选未显示优势；不据此推荐普遍增大安全权重 | [高权重 3→3](../../../runs/MPESpread/eval-n3-comp-local-w15-103k.json)、[高权重 3→5](../../../runs/MPESpread/eval-n5-comp-local-w15-103k.json)；原权重结果见[正式实验](../experiments.md) |
| S1：补偿任务门控 + 原局部惩罚 | Spread seed 0，各续训 499 update、两批各 64 场景。3→7 平均 cost/碰撞有改善，但 reward 下降、3→3 安全完成数下降，严重长尾改善未稳定复现 | 已否决为主线；没有保住任务表现，且恢复原惩罚撤销了已有补偿设计的一部分 | [来源与 12 份评估文件指纹](../../../runs/MPESpread/gate-s1-screening-manifest.json) |
| 边界 critic 补样 / 加权 | 冻结策略拟合诊断的预测改善不稳定，漏报仍高；未建立策略安全改善证据 | 证据不足、暂缓；冻结拟合不能视为新策略的安全收益，不排除未来有针对性的 Vh 修补 | [普通拟合](../../../runs/MPESpread/boundary-fit-ordinary-seed20261208.json)、[边界加权](../../../runs/MPESpread/boundary-fit-boundary_weighted-seed20261208.json) |
| 图局部补偿 B1/B2 | 五组冻结策略诊断作用弱；例如 100k 随机 7-agent 的首次碰撞前 10 步窗口中，551 个全局放行 agent-step 仅被 B1 关闭 1 个、B2 为 0 | 归入失败尝试，停止推进；未进行 B1/B2 策略训练，不表述为训练后已证无效 | 详细设计、五份诊断 JSON 与参考脚本可从 Git 提交 `e8a8c60` 的 `docs/graph-local-compensation/` 回溯 |
| 参数步最小安全修正 | Target seed 0、两臂各 100 update、各 64 场景：3→3 候选完成 61 对 63、碰撞 7 对 8；3→5 完成 61 对 60、碰撞 21 对 20。仅 1/100 次接受修正 | 本最小版初筛未达目标，停止扩训；不外推所有参数步方法无效，也不否定组合理论 | 实验提交 `a2b2131`，`runs/safety-step/target100-v2/{status,audit}.json` 与逐轨迹 eval JSON |

## Vh 时序对齐：实现审计，退出独立创新候选

随机与确定性采集保存的 actor carry 分别为 pre/post，差异来自继承的 DGPPO 路径。Target seed 0 两臂各 100 update、eval seed 5678、各 64 条：3→3 对齐候选完成 63/64、碰撞 4/64，对照 63/64、8/64；3→5 候选 63/64、25/64，对照 60/64、20/64。结果混合，不能判定稳定安全提升，也不能归因为组合补偿的新贡献。若后续保留工程修补，应公平处理原 DGPPO 与提出方法的实现口径；当前证据不证明原 DGPPO 存在理论错误。

本项退出的原因是研究定位，不是宣称工程修补无效。已取消 `vh-alignment-multiseed/dgppo` 的 `runs/vh-multiseed/full110k-v1/` 资源等待队列，状态 `cancelled_before_compute`，0 个计算子任务启动；未启动新的正式训练/评估。独立实现与诊断见 `vh-query-alignment/dgppo`、提交 `0fc928c` / `70fa5ad` 和 `runs/vh-alignment/target100-v2/`；完整编排实现 `cf9cd36`、旧计划可由本仓库 `6a424b7` 回溯。保留所有原始结果、checkpoint 和代码，不回滚现有主方法。

## 未启用的历史备选（未证失败）

这些只曾提出或有旧原型记录，不是当前进行方案，也没有被记作实验无效。

| 备选 | 保留的简记 | 状态 |
|---|---|---|
| 轨迹碰撞事件约束、团队联合梯度版本 | 用原交互事件或团队标量构造额外安全优化信号；需核对联合信用分配与随机/确定性口径 | 未完成策略配对，不作为当前主线 |
| Vh 即时一致性、Vh-floor / margin | 曾考虑即时下界损失及独立原型；旧原型工作树已失效，未找到可核验的训练对照 | 未启用或记录不足，未判失败 |
| 校准误差后的可靠盈余 | 曾推导 `r*≤U⁺−(1−κ)L`，再按同通道补偿 | 缺少可用联合误差界，未实施 |
| 独立风险头、已知模型的动作过滤 | 前者未采用，后者不满足当前未知模型信息边界 | 已撤回推荐，非实验失败 |

旧调研、critic 文献核查、参数步编排及候选比较的完整文档可从提交 `57192cf` 的 `docs/compose-dgcbf/safety-optimization/` 回溯；图局部补偿的旧档见表中 `e8a8c60`。当前方案统一见 [safety-optimization](../safety-optimization/README.md)。

主方法在 Line/Formation 迁移中的负面结果仍属于正式对照证据，保留在 [experiments.md](../experiments.md)，不因整理失败尝试而删除。
