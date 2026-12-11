# 论文理论框架底稿（Compositional DGCBF）

> 对应论文 **Section 3（Preliminaries）** 与 **Section 4（Method & Theoretical Analysis）** 的正式底稿。  
> **状态说明**：Layer 1–3 为已实现且稳定的核心方法骨干（对应 [`compositional_local_dgppo`](../../../dgppo/algo/compositional_local_dgppo.py) 与 [compositional-dgcbf.md](../compositional-dgcbf.md)）；Layer 4 为安全优化模块的理论接口，待 [当前安全优化](../safety-optimization/README.md) 的诊断与配对实验收口后选定唯一分支定稿。

---

## 0. 统一符号表（Notation）

| 符号 | 含义 | 备注 / 代码口径 |
|---|---|---|
| $i \in \{1,\dots,N\}$ | 智能体编号 | 执行时仅用局部观测；训练时共享 GNN 策略参数 $\theta$ |
| $m \in \{1,\dots,M\}$ | 安全约束通道 | 同通道内允许补偿；不同通道禁止互相抵消 |
| $x, x^+$ | 当前与下一联合环境状态 | 未知离散时间动力学 |
| $O_i(x)$ | 智能体 $i$ 的局部观测（或观测历史） | 对应 GNN/RNN 输入 |
| $h_{i,m}(x) \in \mathbb{R}$ | 真实即时安全量（cost 约束函数） | $h_{i,m} \le 0$ 表示安全；$h_{i,m} > 0$ 表示违规 |
| $v_{i,m}(x) := V_{h,i}^{(m)}(O_i(x)) \in \mathbb{R}$ | 有符号局部安全证书 | 简记 $v_{i,m}, v_{i,m}^+$；沿用 DGPPO 确定性策略未来最大约束目标 |
| $\mathcal{S} := \{x \mid v_{i,m}(x) \le 0,\ \forall i,m\}$ | 联合证书安全集 | 须逐智能体、逐通道同时非正 |
| $\Delta t > 0,\ \alpha > 0,\ \kappa := \alpha\Delta t \in (0,1)$ | 时间步长与离散 CBF 衰减率 | 与原 DGPPO 一致 |
| $r_{i,m} := v_{i,m}^+ - (1-\kappa)v_{i,m}$ | 离散 CBF 局部残差 | 残差率 $d_{i,m} := r_{i,m} / \Delta t$ |
| $\beta_{i,m} \in \mathbb{R}$ | 智能体 $i$ 在通道 $m$ 上的显式补偿额 | 仅用于理论推导，训练实现中已消元 |
| $P_m, Q_m, \rho_m$ | 通道内正残差总量、负残差总量、可补偿比例 | 集中训练时跨智能体计算 |
| $\widetilde d_{i,m}, c_{i,m}, g_i, p_{i,m}$ | 分摊残差率、违反量、任务门控、带裕量安全惩罚 | 裕量 $\epsilon := \texttt{cbf\_eps}$ 仅进入 $p_{i,m}$ |

---

## 1. Layer 1：问题设定与 DGPPO 基线（Preliminaries）

考虑具有未知离散时间动力学和局部观测的多智能体安全控制问题。每个智能体 $i$ 根据局部观测 $O_i(x)$ 采样动作，受 $M$ 个安全通道的约束 $h_{i,m}(x) \le 0$。

原 **DGPPO**（Zhang et al., 2025）通过确定性策略 rollout 学习每个智能体各通道的有符号安全值函数 $v_{i,m}(x) = V_{h,i}^{(m)}(O_i(x)) \in \mathbb{R}$，定义证书安全集 $\mathcal{S} = \{x \mid v_{i,m}(x) \le 0,\ \forall i,m\}$，并在每一步对**每个智能体、每个通道**独立施加离散 CBF 局部残差条件：

$$
r_{i,m} := v_{i,m}^+ - (1-\kappa)v_{i,m} \le 0 \qquad (\forall i,m).
\tag{1}
$$

在策略更新中，原 DGPPO 对违反式 (1) 的智能体关闭任务优势并施加局部惩罚 $[d_{i,m}+\epsilon]_+$。

**核心瓶颈**：式 (1) 要求每个智能体在每一步都独自满足指数衰减边界。在多智能体强耦合场景（如目标交叉、狭道错车、编队重构）中，即使某个智能体本身处于深安全区（$v_{i,m} \ll 0$），只要其为了推进任务而使安全裕度收窄速度略快于 $(1-\kappa)$（即 $r_{i,m} > 0$ 但 $v_{i,m}^+ \le 0$），其任务梯度就会被立即阻断，导致系统陷入保守或局部死锁。

---

## 2. Layer 2：从非负 s-CBF 到有符号组合 DGCBF（Part I 核心理论）

### 2.1 与控制理论源头（Structured CLF / s-CBF）的结构差异

在经典分布式控制中，Structured CLF（Jokić & Lazar, 2009; Conte et al., 2016）和 Structured CBF（s-CBF，Ohnemus et al., 2026）通过构造加性全局函数 $h(x) = \sum_\ell h_\ell(x_\ell)$ 并允许局部残差被全局非正松弛项补偿（$\sum_\ell \beta_\ell \le 0$）来放宽单子系统的保守性。

然而，s-CBF 要求局部函数**非负**（$h_\ell: \mathcal{D}_\ell \to \mathbb{R}_{\ge 0}$，安全集为 $h_\ell = 0$），因此 $\sum_\ell h_\ell(x_\ell) \le 0$ 自动等价于 $\forall \ell, h_\ell(x_\ell) = 0$。  
在无模型安全 MARL（如 DGPPO）中，证书 $v_{i,m} \in \mathbb{R}$ 是**有符号的**（安全区内部严格为负）：若直接照搬加性条件 $V_{h,m}^{\mathrm{glob}}(x) := \sum_i v_{i,m}(x) \le 0$，处于深安全区的智能体（大负值）会掩盖另一智能体的违规（正值），导致安全集 $\mathcal{S}$ 的前向不变性失效。

### 2.2 有符号显式补偿定义与消元命题

针对上述符号障碍，我们在保留“同通道求和补偿”的同时，显式补充“禁止耗尽个体安全裕度”的第三约束。

**Definition 1（有符号证书的显式局部补偿条件）**  
给定通道 $m$ 及一次状态转移 $(x, x^+)$，称该转移满足显式局部补偿条件，如果存在补偿向量 $\{\beta_{i,m}\}_{i=1}^N \subset \mathbb{R}$ 使得：

$$
\begin{aligned}
r_{i,m} &\le \beta_{i,m} && (\forall i) && \text{（允许局部正残差）}, \\
\sum_{i=1}^N \beta_{i,m} &\le 0 && && \text{（同通道全局补偿平衡）}, \\
\beta_{i,m} &\le -(1-\kappa)v_{i,m} && (\forall i) && \text{（不耗尽个体安全裕度）}.
\end{aligned}
\tag{2}
$$

**Proposition 1（逐转移消元等价性与证书安全集前向不变性）**  
设 $0 < \kappa < 1$。
1. **逐转移等价性**：对任意给定转移 $(x, x^+)$，存在自由补偿额 $\{\beta_{i,m}\}_{i=1}^N \subset \mathbb{R}$ 满足式 (2)，当且仅当该转移满足**无显式 $\beta$ 的组合条件**：
   $$
   \sum_{i=1}^N r_{i,m} \le 0, \qquad v_{i,m}^+ \le 0 \quad (\forall i).
   \tag{3}
   $$
2. **证书安全集不变性与全局裕度边界**：假设固定同一套证书函数 $\{V_{h,i}^{(m)}\}$，初态 $x_0 \in \mathcal{S}$，且实际执行的每一步转移 $(x_t, x_{t+1})$ 对所有通道 $m$ 均满足式 (3)。则对所有 $t \ge 0$：
   - $x_t \in \mathcal{S}$（证书安全集前向不变）；
   - 全局加性势能 $V_{h,m}^{\mathrm{glob}}(x_t) := \sum_{i=1}^N v_{i,m}(x_t) \le 0$ 满足
     $$
     V_{h,m}^{\mathrm{glob}}(x_{t+1}) \le (1-\kappa) V_{h,m}^{\mathrm{glob}}(x_t) \le (1-\kappa)^{t+1} V_{h,m}^{\mathrm{glob}}(x_0) \le 0,
     $$
     即团队整体的负安全裕度每步衰减比例不超过 $\kappa$。
3. **推论（物理安全充分条件）**：若上述固定证书在可达状态上进一步满足有效上界 $v_{i,m}(x) \ge h_{i,m}(x)$（$\forall i,m$），则 $h_{i,m}(x_t) \le 0$ 对所有 $t \ge 0$ 成立。

**Proof.**
- *等价性（$\Rightarrow$）*：对式 (2) 第一式关于 $i$ 求和并结合第二式，立得 $\sum_i r_{i,m} \le \sum_i \beta_{i,m} \le 0$。将第一式与第三式联立，得
  $$
  v_{i,m}^+ = (1-\kappa)v_{i,m} + r_{i,m} \le (1-\kappa)v_{i,m} + \beta_{i,m} \le 0 \quad (\forall i).
  $$
- *等价性（$\Leftarrow$）*：直接取 $\beta_{i,m} := r_{i,m}$。式 (2) 第一式取等；第二式即 $\sum_i r_{i,m} \le 0$；第三式化为 $v_{i,m}^+ - (1-\kappa)v_{i,m} \le -(1-\kappa)v_{i,m} \iff v_{i,m}^+ \le 0$，由式 (3) 成立。
- *不变性与全局边界*：对 $t$ 归纳。$t=0$ 时 $x_0 \in \mathcal{S}$。若 $x_t \in \mathcal{S}$，式 (3) 第二式直接给出 $v_{i,m}(x_{t+1}) \le 0$（$\forall i,m$），即 $x_{t+1} \in \mathcal{S}$。由式 (3) 第一式展开 $\sum_i (v_{i,m}(x_{t+1}) - (1-\kappa)v_{i,m}(x_t)) \le 0$ 即得全局势能不等式；由于 $1-\kappa > 0$ 且 $V_{h,m}^{\mathrm{glob}}(x_0) \le 0$，递推即得上界。物理安全推论由 $h_{i,m}(x_t) \le v_{i,m}(x_t) \le 0$ 立即成立。$\square$

> **Remark 1（与原 s-CBF 局部化假设的精确边界）**  
> 在原 s-CBF（Ohnemus et al., 2026）中，$\beta_\ell(x_{\mathcal{N}_\ell})$ 须是仅依赖邻居状态的连续函数且在整个状态域上一致可行；在该结构约束下，逐转移消元 $\beta_{i,m}=r_{i,m}$ 不再自动等价。本文的消元服务于 CTDE 集中式训练信号构造，而不宣称建立了已知模型下的全域局部 s-CBF 综合或在线可恢复性定理。

**Proposition 2（可行转移集合的严格放宽）**  
设 $x \in \mathcal{S}$ 且 $0 < \kappa < 1$。对任意通道 $m$，满足原 DGPPO 局部条件式 (1) 的转移集合是满足组合条件式 (3) 的转移集合的**真子集**。

**Proof.**
- *包含性*：若 $r_{i,m} \le 0$ 对所有 $i$ 成立，则显然 $\sum_i r_{i,m} \le 0$；又因 $x \in \mathcal{S} \Rightarrow v_{i,m} \le 0$ 且 $1-\kappa > 0$，有 $v_{i,m}^+ = (1-\kappa)v_{i,m} + r_{i,m} \le (1-\kappa)v_{i,m} \le 0$，故式 (3) 成立。
- *严格性*：取 $N=2$、$\kappa=0.3$、当前状态 $v = (-1.0, -0.2) \in \mathcal{S}$、下一状态 $v^+ = (-0.65, -0.19)$。此时 $r_1 = -0.65 - 0.7(-1.0) = +0.05 > 0$（违反式 (1)），$r_2 = -0.19 - 0.7(-0.2) = -0.05$，满足 $r_1 + r_2 = 0 \le 0$ 且 $v_1^+, v_2^+ \le 0$，故满足式 (3)。$\square$

*直观物理语义（错车/让行场景）*：智能体 1 原本有充足安全裕度（$v_1 = -1.0$），为了绕行或快速通过目标区域略微逼近安全边界（$v_1^+ = -0.65$，仍严格安全，仅逼近速度略快于固定衰减率 $1-\kappa$），而智能体 2 同步保持或扩大相对裕度（$r_2 = -0.05$）吸收该正残差。原 DGPPO 会截断智能体 1 的任务更新，而组合条件允许该协调动作发生。

---

## 3. Layer 3：组合条件的逐智能体信用分配与策略更新信号（Part I 实现理论）

在集中训练、分散执行（CTDE）架构下，需将通道级联合条件式 (3) 转化为每个智能体 $i$ 的标量门控 $g_i$ 与安全惩罚 $p_{i,m}$。记残差率 $d_{i,m} := r_{i,m}/\Delta t$ 及 $[z]_+ := \max(z, 0)$。

对每个采样转移与通道 $m$，定义正/负残差总量与可补偿比例：

$$
P_m := \sum_{i=1}^N [d_{i,m}]_+, \qquad Q_m := \sum_{i=1}^N [-d_{i,m}]_+, \qquad
\rho_m :=
\begin{cases}
\min\!\left(1,\dfrac{Q_m}{P_m}\right), & P_m > 0, \\
1, & P_m = 0.
\end{cases}
\tag{4}
$$

将未被负残差抵消的正残差按比例分摊回产生正残差的智能体：

$$
\widetilde d_{i,m} := (1 - \rho_m)[d_{i,m}]_+.
\tag{5}
$$

结合下一步局部安全条件，定义统一非负违反量 $c_{i,m}$、逐智能体任务门控 $g_i$ 与带裕量 $\epsilon := \texttt{cbf\_eps}$ 的安全惩罚 $p_{i,m}$：

$$
c_{i,m} :=
\begin{cases}
\max\!\left\{\widetilde d_{i,m},\ \left[v_{i,m}^+/\Delta t\right]_+\right\}, & x \in \mathcal{S}, \\
[d_{i,m}]_+, & x \notin \mathcal{S},
\end{cases}
\qquad
g_i := \mathbf{1}\bigl\{c_{i,m} = 0,\ \forall m\bigr\},
\tag{6}
$$

$$
p_{i,m} :=
\begin{cases}
\min\!\left\{[c_{i,m} + \epsilon]_+,\ [d_{i,m} + \epsilon]_+\right\}, & x \in \mathcal{S}, \\
[d_{i,m} + \epsilon]_+, & x \notin \mathcal{S}.
\end{cases}
\tag{7}
$$

在 $\mathcal{S}$ 外退回原 DGPPO 判据 $[d_{i,m}]_+$，是为了避免强求智能体一步回到安全集而破坏恢复梯度。最终构造混合优势 $A_i^0 = -\bigl(g_i A_{l,i} + w \max_m p_{i,m}\bigr)$（沿 cost 最小化约定，其中 $A_{l,i}$ 为任务优势）。

**Proposition 3（比例分配与更新信号的代数性质）**  
对任意给定采样转移、固定证书 $V_h$ 及 $0 < \kappa < 1$：
1. **残差守恒**：对任意通道 $m$，
   $$
   \sum_{i=1}^N \widetilde d_{i,m} = \left[\sum_{i=1}^N d_{i,m}\right]_+.
   $$
2. **全员门控充要性**：当 $x \in \mathcal{S}$ 时，所有智能体的任务门控同时开启（$\forall i,\ g_i = 1$），当且仅当转移对所有通道 $m$ 均满足组合条件式 (3)。
3. **固定样本单调性**：对任意 $(x, x^+)$ 与任意 $(i,m)$，有
   $$
   0 \le c_{i,m} \le [d_{i,m}]_+, \qquad g_i^{\mathrm{DGPPO}} \le g_i, \qquad p_{i,m} \le [d_{i,m}+\epsilon]_+,
   $$
   其中 $g_i^{\mathrm{DGPPO}} := \mathbf{1}\{[d_{i,m}]_+ = 0,\ \forall m\}$。

**Proof.**
1. 由定义 $\sum_i d_{i,m} = P_m - Q_m$。若 $P_m = 0$，则 $\forall i,\ [d_{i,m}]_+ = 0 \Rightarrow \widetilde d_{i,m} = 0$，同时 $P_m - Q_m = -Q_m \le 0$，故两侧均为 $0$。若 $P_m > 0$，则
   $$
   \sum_i \widetilde d_{i,m} = (1-\rho_m) P_m = P_m - \min(P_m, Q_m) = \max(0, P_m - Q_m) = \left[\sum_i d_{i,m}\right]_+.
   $$
2. 当 $x \in \mathcal{S}$ 时，$(\forall i, g_i = 1) \iff (\forall i,m,\ c_{i,m} = 0) \iff (\forall i,m,\ \widetilde d_{i,m} = 0 \text{ 且 } [v_{i,m}^+/\Delta t]_+ = 0)$。由非负性与性质 1，$(\forall i,\ \widetilde d_{i,m} = 0) \iff \sum_i \widetilde d_{i,m} = 0 \iff \sum_i d_{i,m} \le 0 \iff \sum_i r_{i,m} \le 0$；且 $[v_{i,m}^+/\Delta t]_+ = 0 \iff v_{i,m}^+ \le 0$。
3. 当 $x \notin \mathcal{S}$ 时，各项取等。当 $x \in \mathcal{S}$ 时，$v_{i,m} \le 0$ 且 $1-\kappa > 0$，故
   $$
   d_{i,m} = \frac{v_{i,m}^+ - (1-\kappa)v_{i,m}}{\Delta t} \ge \frac{v_{i,m}^+}{\Delta t} \implies \left[\frac{v_{i,m}^+}{\Delta t}\right]_+ \le [d_{i,m}]_+.
   $$
   又因 $0 \le 1-\rho_m \le 1$，有 $0 \le \widetilde d_{i,m} \le [d_{i,m}]_+$，故 $0 \le c_{i,m} \le [d_{i,m}]_+$。由此 $c_{i,m}=0$ 的样本集包含 $[d_{i,m}]_+=0$ 的样本集，得 $g_i^{\mathrm{DGPPO}} \le g_i$；式 (7) 中的 $\min$ 直接保证 $p_{i,m} \le [d_{i,m}+\epsilon]_+$。$\square$

> **Remark 2（为何门控与惩罚必须由同一 $c_{i,m}$ 耦合 + 为什么单独放松不等于安全改善）**  
> 1. 仅放宽门控而保留原局部惩罚（如消融 S1），或仅修改惩罚而保留严格局部门控，都会破坏“任务放行边界与安全惩罚边界的一致性”（已有阴性对照见 [failed-attempts/README.md](../failed-attempts/README.md)）。  
> 2. Proposition 3 是**固定转移与固定证书下训练信号的代数性质**，并不意味着训练后策略的真实碰撞率不增。事实上，放松逐样本惩罚并扩大任务放行集，会改变策略访问分布并放大任务梯度相对安全信号的权重——这正是 Layer 4 需要解决的核心科学问题。

---

## 4. Layer 4：理论到实践的鸿沟与安全优化模块接口（Part II，待实验定案）

### 4.1 为什么 Proposition 1–3 不自动带来低碰撞率（Three Theory-to-Practice Gaps）

在当前阶段性开发实验（[results.md](../results.md)）中，`compositional_local_dgppo` 在 Spread 和 Target 上显著提升了任务完成率，但碰撞率同步升高（注：此为驱动后续安全优化的阶段性诊断现象，非最终论文结果）。从理论视角，这源于 Proposition 1 的前提与实际 RL 训练之间的三条结构性鸿沟：

1. **Gap 1（证书近似与分布偏移误差）**：学习型 $V_h$ 在有限采样、局部观测混叠及跨规模迁移（3→5/7）下未必满足 $v_{i,m} \ge h_{i,m}$，且确定性 rollout 监督与随机策略查询之间存在分布差。
2. **Gap 2（软策略优化而非逐步硬过滤）**：PPO 惩罚项不强制每步实际转移满足式 (3)。
3. **Gap 3（共享参数与自适应优化器下的任务-安全干扰）**：DGPPO 原文 Theorem A2 对门控的梯度投影解释依赖跨状态参数梯度正交假设；在共享 GNN/RNN 参数、混合优势 PPO clipping 和 Adam 动量预条件下，大量被放行的任务更新仍会直接侵蚀少数危险样本上的安全策略响应。

### 4.2 安全优化理论接口（视 [当前安全优化](../safety-optimization/README.md) 诊断结果择一接入）

> **状态**：以下为历史候选接口。参数步最小版已初筛未达目标，Vh 时序对齐已归类为继承实现修补并退出独立创新候选，其余旧备选未启用，简记见 [failed-attempts](../failed-attempts/README.md)。当前待论证设计为随机前缀／确定性后缀补 Vh 覆盖，见 [当前安全优化](../safety-optimization/README.md)；论文主方法以实际验证结果收口。

#### 分支 A（历史候选；最小版初筛未达目标）：实际策略参数步的最小安全修正（Task-Budgeted Parameter-Step Correction）
- **核心思路**：不撤销组合补偿（完整保留 $V_h, c_{i,m}, g_i, p_{i,m}$ 与原 PPO/Adam 候选步 $\Delta_0 = \theta_c - \theta_0$），而是对**经过混合 clipping、熵项与 Adam 后的实际参数步**做最小修正，同时用显式预算 $\eta$ 保护原候选步的任务进展。
- **局部辅助量**：冻结本批 $a_i = g_i A_{l,i}$、$q_i = \max_m p_{i,m}$ 及重放参考 $\ell_i^P(\theta_0)$，定义
  $$
  T(\theta) := \widehat{\mathbb{E}}[\rho_i^P(\theta) a_i], \qquad S(\theta) := \widehat{\mathbb{E}}[\rho_i^P(\theta) q_i],
  $$
  当原候选步触发安全 surrogate 恶化（$S(\theta_c) > S_{\max}$）时，求解至多二维活跃集 QP：
  $$
  \min_{\Delta}\ \frac{1}{2}\|\Delta - \Delta_0\|^2 \quad \text{s.t.}\quad g_S^\top \Delta \le -m_S,\quad g_T^\top \Delta \le T_{\max} - T_0,
  \tag{8}
  $$
  并在实际参数点 $\theta_0 + \Delta$ 做非线性验收与显式回退。
- **可证明的局部性质（Lemma 4A，仅针对冻结批次 $L$-smooth surrogate）**：若 $S, T$ 在局部为 $L_S, L_T$-smooth，且梯度估计误差分别不超过 $e_S, e_T$，则任意满足式 (8) 的修正步 $\Delta$ 满足
  $$
  S(\theta_0+\Delta) - S(\theta_0) \le -m_S + e_S\|\Delta\| + \frac{L_S}{2}\|\Delta\|^2, \qquad
  T(\theta_0+\Delta) - T(\theta_0) \le (T_{\max}-T_0) + e_T\|\Delta\| + \frac{L_T}{2}\|\Delta\|^2.
  $$
  *诚实边界*：该引理刻画的是经验 surrogate 的一步局部控制，不直接等价于真实碰撞概率单调下降定理；必须配合实证检验其是否缓解共享参数干扰并改善真实任务-安全前沿。

#### 分支 B（若诊断证明瓶颈在于 $V_h$ 漏报或已有 $p$ 信号不足）
- **B1（轨迹碰撞事件概率约束）**：利用原始反馈定义轨迹碰撞事件 $Y(\tau) = \mathbf{1}\{\exists t,i,m:\ h_{t,i,m} > 0\}$ 与 $R(\theta) = \mathbb{E}_{\pi_\theta}[Y(\tau)]$，在保护任务预算的前提下引入似然比事件梯度修正。
- **B2（同一 $V_h$ 的即时一致性与误差传播补偿）**：
  - 短期：在确定性回归外加入实际访问状态的即时一致性损失 $\mathbb{E}[[h_t - \widehat{V}_h(z_t)]_+^2]$；
  - 长期理论扩展：若可建立联合误差区间 $L_i \le v_i^* \le U_i$、$L_i^+ \le v_i^{*+} \le U_i^+$，则真实残差满足 $r_i^* \le U_i^+ - (1-\kappa)L_i =: \overline{r}_i$，可在误差界之上继续保留同通道盈余补偿 $\sum_i \overline{r}_i \le 0$ 且 $U_i^+ \le 0$（零误差时退化回式 (3)）。历史假设与校准缺口按 [failed-attempts](../failed-attempts/README.md) 中的 Git 提交回溯。
