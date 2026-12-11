# 论文整理与文献工作 TODO 清单

> 按依赖关系分组管理，方便在安全优化实验并行推进期间持续产出，避免与实验线冲突。

---

## A. 当前可立即推进（零实验依赖）

### 理论精修
- [ ] **审校符号一致性**：逐项核对 [theory-framework.md](theory-framework.md) 中的符号（$v_{i,m}, r_{i,m}, d_{i,m}, \widetilde d_{i,m}, c_{i,m}, g_i, p_{i,m}, \kappa, \epsilon$）与 [compositional-dgcbf.md](../compositional-dgcbf.md) 及代码实现的一致性，确保进入 LaTeX 时零冲突。
- [ ] **设计 Fig. 1 几何构造与数值算例**：把 Proposition 2 的二维标量反例扩展为一个直观的 2-agent / 3-agent 错车让行示意图（标出安全边界、$v_i$、$v_i^+$、$r_i$ 与 $\beta_i$），同时画出“朴素求和负值掩盖违规”的对照小图。
- [ ] **起草 Section 1（Intro）、Section 2（Related Work）与 Section 3（Preliminaries）中文/英文初稿**：此三节与最终安全优化模块基本解耦，可先出第一版。

### 文献补查与核验
- [ ] **确定目标投稿会议/期刊**（如 ICLR / NeurIPS / CoRL / ICRA / RA-L）：决定正文页数限制、理论-实验篇幅配比与格式模板。
- [ ] **补查 Safe MARL 经典对比基线文献**：核查并在 [references.md](references.md) 补充 MAPPO-Lagrangian、MACPO（Gu et al.）、Safe-MARL benchmark（如 Safe-MAMuJoCo / VMAS / MPE 原始论文）的一手 BibTeX，完善 Related Work 第 2.3 节。
- [ ] **补查 2025–2026 预印本发表状态**：
  - `ohnemus2026dpcbf`（`arXiv:2603.29560`）投稿/发表进展；
  - `jagtap2020compositional`（`arXiv:2002.00257`）与 `lavaei2022compositional`（`arXiv:2208.03476`）对应的正式期刊/会议版本页码；
  - 如最终选用路线二或 critic 补强，再核验 `arXiv:2510.18478`（USC）、`arXiv:2611.19616`（RSGF-RL 扩展）、`arXiv:2611.25426`（CCPO）的完整作者列表与正式出版信息。
- [ ] **核查 DGPPO 原文 Theorem A2 / B.1 与本项目的精确对应表述**：在 Section 4.3 引出“共享参数更新干扰”时，精准引用 DGPPO 原文的跨状态参数梯度正交假设，避免不准确转述。

---

## B. 与实验线的联动点（依赖 [当前安全优化](../safety-optimization/README.md) 进度）

- [ ] **接入旁路诊断结论（Milestone 1）**：根据 Target / Spread 旁路诊断结果（$V_h$ 漏报率、$p$ 覆盖率、原 Adam 候选步 $\Delta S/\Delta T$、RNN 重放偏差），定稿 [theory-framework.md](theory-framework.md) 第 4.1 节的实证动机，并锁定 Fig. 3 诊断图结构。
- [ ] **选定 Layer 4 / Section 4.3 唯一主分支（Milestone 2）**：
  - Vh 时序对齐已归类为继承实现修补并退出独立创新候选；当前待论证设计为随机前缀／确定性后缀补 Vh 覆盖（详见 [当前安全优化](../safety-optimization/README.md)），待验证并确认是否构成独立方法贡献后再写入正式算法框。
  - 参数步最小版已初筛未达目标，其他旧备选未启用；统一在 [failed-attempts](../failed-attempts/README.md) 简记，不作为并行实验主线。
- [ ] **确定最终论文基准环境集与主表口径（Milestone 3）**：当前 MPE 数据仅为阶段性开发结果；安全优化方法定型后，淘汰迁移定义失配的过渡环境（如 Line/Formation 跨规模），选定最终正式基准套件（含是否补充非 MPE 连续动力学环境），在统一配置与多 seed 下补齐任务完成率、碰撞率、无碰撞完整任务完成率及长尾指标。
- [ ] **规划最终统一消融（Milestone 4）**：在定稿方法与最终基准上，决定 Table 2 必做消融（去安全优化模块、拆散门控/惩罚耦合、调权重等）的统一多 seed 预算，不再直接沿用早期零散单 seed 历史快照。

---

## C. 迁出至独立 LaTeX 论文仓库前的检查表

> 建议在安全优化主线收口、开始正式写 LaTeX 时，在 `dgppo` 仓库**外部**新建独立 Git 仓库（避免嵌套 `.git` 或 submodule 干扰多 worktree 干净状态检查）。

- [ ] 在外部独立论文仓库建立目录：`tex/`、`bib/`、`figures/`、`scripts/`（仅绘图）与 `results-manifest.md`。
- [ ] 将 [references.md](references.md) 的 BibTeX 导出为 `bib/references.bib`，并在 Overleaf/本地编译验证零 citation warning。
- [ ] 在 `results-manifest.md` 中为每张主表、消融表和曲线图登记对应的 `dgppo` commit hash、评估 seed（区分开发集 `5678` 与最终保留集 `9012`）及原始评估 JSON 路径。
- [ ] 核对最终正文中的所有数学声明：不将软训练 PPO 或经验 surrogate 引理夸大为硬物理安全保证。
