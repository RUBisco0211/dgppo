# HANDOFF：图局部补偿候选方案

> 更新日期：2026-12-09。状态：暂缓推进，留存待验证。已完成参考公式核验和冻结策略诊断，尚无 B1/B2 策略训练结果。

本方案已集中归档至 [docs/graph-local-compensation/](docs/graph-local-compensation/README.md)，包含：

- B1/B2 的设计、反对称补偿流与接收截断证明、理论限制。
- [冻结策略验证结果](docs/graph-local-compensation/validation.md)、五份原始诊断 JSON 和诊断参考脚本。
- 当前证据偏弱的原因，以及碰撞原因分解、独立 seed 复核和配对短续训的重启条件。

现行方法仍见 [compositional-dgcbf.md](docs/compose-dgcbf/compositional-dgcbf.md)。图局部补偿尚不作为已验证的论文改进；后续代码与实验按 [AGENTS.md](AGENTS.md) 在独立工作树中进行。
