# 局部补偿式 Compositional DGCBF

- [理论与当前实现](compositional-dgcbf.md)：有符号证书的组合条件、逐 agent 补偿安全优势及保证的边界。
- [ST-DGCBF：瞬时安全裕度与有限步恢复](st-dgcbf.md) 独立记录联合理论、证明、实现设计与 CAMAR 初筛。
- [实验简表](results.md)：3-agent 训练、三个训练 seed 汇总的任务完成率与碰撞率。
- [正式实验结果](experiments.md)：当前方法与 DGPPO 的多 seed 对照、跨规模迁移及原权重续训。
- [安全优化](safety-optimization/README.md)：仅保留当前 Vh 时序对齐与随机前缀／确定性后缀补覆盖方案。
- [论文框架与文献](paper-framework/README.md)：理论框架底稿、论文提纲与图表规划、核验引用清单（BibTeX）及写作 TODO。
- [环境调研与适配](environment-transform/README.md)：环境来源、JAX/VMAS benchmark 选型、系列级适配及原生安全约束备选。
- [失败与退出尝试简记](failed-attempts/README.md)：已否决方案、阴性消融及证据不足的尝试，只保留结论和原始数据入口。

当前实现入口是 `compositional_local_dgppo`。MPESpread 3-agent 的三个训练 seed 均显示任务到达率优势，但安全结果不一致；MPETarget 的任务优势伴随更多碰撞；MPELine 的任务结果随训练 seed 变化。各环境的逐轨迹评估 JSON 保存在 `runs/<环境>/eval-*.json`，训练日志和 checkpoint 仅保存在本地。
