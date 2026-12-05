# 局部补偿式 Compositional DGCBF

- [理论与当前实现](compositional-dgcbf.md)：有符号证书的组合条件、逐 agent 补偿安全优势及保证的边界。
- [实验结果](experiments.md)：同场景 DGPPO 对照；早期共享惩罚版和门控放宽版仅作为历史消融。

当前实现入口是 `compositional_local_dgppo`。MPESpread 3-agent 的三个训练 seed 均显示任务到达率优势，但安全结果不一致；MPETarget 的任务优势伴随更多碰撞；MPELine 的任务结果随训练 seed 变化。各环境的逐轨迹评估 JSON 保存在 `runs/<环境>/eval-*.json`，训练日志和 checkpoint 仅保存在本地。
