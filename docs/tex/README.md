# CoR-DGPPO 论文理论框架与方法（IEEE 双栏紧凑初稿）

本目录存放采用官方 `IEEEtran` 双栏格式的论文**理论框架与方法部分**中文紧凑初稿（已通过 `\Method` / `\SpatialMethod` 宏统一控制方法名 `CoR-DGPPO` / `Co-DGPPO`）。

## 目录结构

- `main.tex`：主文档（`IEEEtran` 双栏 + `ctex` `scheme=plain`、紧凑定理环境与方法名宏）
- `references.bib`：BibTeX 文献库（`IEEEtran.bst` 格式）
- `sections/01_preliminaries.tex`：Section I 问题设定与研究动机（含单栏 TikZ 动机图）
- `sections/02_method.tex`：Section II 方法（同通道空间补偿、安全前缀有限步恢复、策略优化与单栏算法 1）
- `sections/03_theory.tex`：Section III 理论分析（命题 1、定理 1 及短证明、推论 1、命题 2）
- `sections/appendix.tex`：附录 A（正文证明）、附录 B（结构性质与固定样本排序）、附录 C（二阶矩概率界）
- `Makefile`：编译脚本

## 编译方法

本机已用户级安装 TinyTeX（软链在 `~/.local/bin`），运行：

```bash
cd docs/tex
make pdf
# 若 ~/.local/bin 不在 PATH 中：
make pdf TEX=~/.TinyTeX/bin/x86_64-linux/xelatex BIB=~/.TinyTeX/bin/x86_64-linux/bibtex
```
