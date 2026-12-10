# 局部补偿式 Compositional DGCBF

- [理论与当前实现](compositional-dgcbf.md)：有符号证书的组合条件、逐 agent 补偿安全优势及保证的边界。
- [实验简表](results.md)：3-agent 训练、三个训练 seed 汇总的任务完成率与碰撞率。
- [实验结果](experiments.md)：同场景 DGPPO 对照；早期共享惩罚版和门控放宽版仅作为历史消融。
- [当前安全优化计划](safety-optimization-plan.md)：保留原组合理论及补偿训练设计；恢复原局部惩罚的 S1 仅作诊断对照。
- [安全改进候选与信息边界](safety-improvement-directions.md)：同一 Vh 的诊断方向及暂缓备选。
- [安全优化短续训记录](safety-optimization-results.md)：S1 的配对评估、任务代价与复核结果。
- [图局部补偿候选方案](../graph-local-compensation/README.md)：B1/B2 设计与冻结策略诊断归档；暂缓推进，尚未证明训练收益。

当前实现入口是 `compositional_local_dgppo`。MPESpread 3-agent 的三个训练 seed 均显示任务到达率优势，但安全结果不一致；MPETarget 的任务优势伴随更多碰撞；MPELine 的任务结果随训练 seed 变化。各环境的逐轨迹评估 JSON 保存在 `runs/<环境>/eval-*.json`，训练日志和 checkpoint 仅保存在本地。
