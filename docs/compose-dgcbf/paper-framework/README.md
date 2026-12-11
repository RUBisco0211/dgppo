# 论文框架与文献整理（`paper-framework`）

本目录集中管理 Compositional DGCBF 论文的**理论底稿、整体结构、文献脉络与写作 TODO**，与实验推进解耦：

- [理论框架底稿](theory-framework.md)：统一符号表、Layer 1–3 核心定义/命题/完整证明草稿，以及 Layer 4 安全优化理论接口。
- [论文整体框架](paper-outline.md)：候选标题、四步叙事主线、贡献点、逐章节提纲、Fig/Table 清单及审稿人质疑预演。
- [文献脉络与引用清单](references.md)：理论血统图谱、按 Related Work 四大主线整理的文献对比表，以及核验后的 BibTeX 条目。
- [文献与写作 TODO](todo.md)：按“可立即推进 / 依赖实验线 / 迁出独立 LaTeX 仓”分类的任务清单。

## 协作与边界约定

1. **只管论文框架，不替代实验记录**：核心算法定义以 [compositional-dgcbf.md](../compositional-dgcbf.md) 为准，正式数值以 [experiments.md](../experiments.md) 和 [results.md](../results.md) 为准，安全优化实验编排以 [当前安全优化](../safety-optimization/README.md) 为准。
2. **骨干定稿、模块解耦**：Layer 1–3（有符号组合条件、消元等价、比例信用分配）已稳定，可直接打磨为正文；Layer 4 / Section 4.3（安全优化模块）保留可插拔接口，待另一边诊断与配对实验定案后再收敛为唯一方案。
3. **后续迁出规划**：进入正式 LaTeX 排版与大体积图表管理阶段后，在 `dgppo` 仓库**外部**新建独立论文 Git 仓库（不在本项目内嵌子仓库或 submodule，以免影响多 worktree 干净工作树检查）。
