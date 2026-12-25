# Compose 与 Recovery

## 论文

理论只维护以下两份文档。第一次阅读从正文开始。

1. [论文正文框架](st-theory-framework.md) 用同一个双智能体例子解释空间补偿、有限步恢复和主要结论。
2. [证明与待解决问题](st-theory-proofs.md) 给出推导、反例、训练公式和安全误差分析，区分已证结论与仍需验证的假设。

准备写 LaTeX 初稿时，见[论文写作交接](paper-handoff.md)。

## 实验

| 要查的内容 | 文档 |
|---|---|
| CAMAR Corridor 与 Crossroads 的跨服务器训练、验收和回传 | [服务器交接](camar-handoff.md) |
| CAMAR 三个种子的主结果、历史消融、跨设备复评和 MPE 汇总 | [实验结果](results.md) |
| MPE 逐种子对照、规模迁移、续训、Recovery 配置与结果文件 | [MPE 实验记录](experiments.md) |
| 退出的方案、阴性消融和未验证的备选 | [历史尝试](failed-attempts/README.md) |

Compose 与 Recovery 都使用 [`compositional_local_dgppo`](../../dgppo/algo/compositional_local_dgppo.py)。复现时分别设置 `--recovery-horizon 0` 和 `--recovery-horizon 8`。早期的 `compose_dgppo` 使用联合门控，实验表中的 Compose 指逐智能体补偿版。

## 资料

- [参考文献与 BibTeX](references.md)
- [环境支持范围与选型](environment-transform/README.md)
- [MPE 任务来源与引用](environment-transform/mpe-environment-provenance.md)
