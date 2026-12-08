# 局部补偿式 Compositional DGCBF

> 当前方法对应 [`compositional_local_dgppo`](../../dgppo/algo/compositional_local_dgppo.py)。本文先给出显式补偿的理论形式，再说明补偿变量消去后的单步条件及训练中使用的安全优势。神经网络 $V_h$ 和 PPO 损失本身不提供物理安全保证。

## 显式补偿的组合式 DGCBF

以下给出显式补偿的完整理论形式；它借鉴了[s-CBF 原论文](https://arxiv.org/html/2603.29560)的**求和与局部补偿思路**，暂省略安全通道 $m$。令 $v_i(x):=V_{h,i}(O_i(x))$ 为 DGPPO 的有符号安全证书，$r_i:=v_i^{+}-(1-\kappa)v_i$（$0<\kappa<1$），证书安全集仍为 $\mathcal S=\{x\mid v_i(x)\le0,\ \forall i\}$。定义加性函数

$$
V_h^{\mathrm{glob}}(x):=\sum_i v_i(x).
$$

对一次实际转移，引入每个智能体的补偿额 $\beta_i$，要求

$$
\begin{aligned}
r_i&\le\beta_i &&\text{（允许局部残差为正）},\\
\sum_i\beta_i&\le0 &&\text{（正残差由其他智能体补偿）},\\
\beta_i&\le-(1-\kappa)v_i &&\text{（不耗尽该智能体的安全裕度）}.
\end{aligned}
$$

前两项相加给出加性函数的演化条件：

$$
V_h^{\mathrm{glob}}(x^{+})-(1-\kappa)V_h^{\mathrm{glob}}(x)
=\sum_i r_i\le\sum_i\beta_i\le0.
$$

第一、三项又给出 $v_i^{+}\le(1-\kappa)v_i+\beta_i\le0$。因此，若初态在 $\mathcal S$，并且**每个实际执行的转移**都满足三项条件，则证书安全集保持不变。由于 $v_i$ 可以为负，$V_h^{\mathrm{glob}}\le0$ 本身不代表所有智能体安全；第三项是本构想相对原论文非负 s-CBF 新增的条件。

给定一次转移，若 $\beta_i$ 可自由选取，以上三项**等价于** $\sum_i r_i\le0$ 和 $v_i^{+}\le0\ (\forall i)$：反向直接取 $\beta_i=r_i$。这就是下节使用的简化形式。若要求 $\beta_i$ 仅依赖邻居状态并在整个状态域上可行，这一逐转移消元不再自动成立；当前训练实现没有验证原 s-CBF 的全域条件或恢复保证。

## 1. 有符号证书与组合条件

对智能体 $i$ 和安全通道 $m$，定义有符号证书及其安全集：

$$
v_{i,m}(x) := V_{h,i}^{(m)}\bigl(O_i(x)\bigr) \in \mathbb{R},
\qquad
\mathcal{S} := \bigl\{x \mid v_{i,m}(x) \le 0,\ \forall i,m\bigr\}.
$$

下文用 $v_{i,m}$ 和 $v_{i,m}^{+}$ 分别表示 $v_{i,m}(x)$ 和 $v_{i,m}(x^{+})$。令 $\Delta t>0$、$\kappa:=\alpha\Delta t\in(0,1)$。原 DGPPO 对每个智能体、每个通道要求局部残差非正：

$$
r_{i,m} := v_{i,m}^{+}-(1-\kappa)v_{i,m} \le 0
\qquad (\forall i,m).
$$

新方案的组合条件（1）允许**同一安全通道内**的正、负残差互相补偿，同时单独保留每个智能体的下一步证书条件：

$$
\begin{aligned}
\sum_i r_{i,m} &\le 0 && (\forall m),\\
v_{i,m}^{+} &\le 0 && (\forall i,m).
\end{aligned}
$$

式 (1) 就是上一节三个显式补偿条件消去 $\beta_i$ 后的形式，在这里分别用于每个安全通道 $m$；不同通道不能互相抵消。

若**同一个有效证书**在每步固定使用、初态在 $\mathcal S$、实际执行的每个转移都满足式 (1)，则由下一步局部条件归纳得到证书安全集不变。要进一步推出物理安全，还需证书相对真实安全量的有效界，例如 $v_{i,m}\ge h_{i,m}$。$\sum_i v_{i,m}\le0$ 单独不能判定安全，因为负值可能掩盖某个正值。式 (1) 中的求和约束负责允许局部演化互补，逐智能体的下一步约束负责维持安全集。

在 $x\in\mathcal S$ 时，原 DGPPO 的逐局部残差条件蕴含式 (1)，反向一般不成立。例如 $\kappa=0.3$、$v=(-1,-0.2)$、$v^{+}=(-0.65,-0.19)$，则 $r=(0.05,-0.05)$：第一位智能体的局部残差为正，但两个下一步证书均安全且残差和为零。这个例子只说明**约束集合可能严格放宽**；实际环境中是否存在可执行且有利于任务的补偿动作仍需验证。

## 2. 把联合条件分配到各智能体的更新

代码使用残差率，并记 $[z]_+:=\max(z,0)$：

$$
d_{i,m} := \frac{r_{i,m}}{\Delta t}
= \frac{v_{i,m}^{+}-v_{i,m}}{\Delta t}+\alpha v_{i,m}.
$$

对每个采样转移、每个安全通道，计算正残差总量 $P_m$、负残差总量 $Q_m$，以及可补偿比例 $\rho_m$：

$$
P_m := \sum_i[d_{i,m}]_+,
\qquad
Q_m := \sum_i[-d_{i,m}]_+.
$$

$$
\rho_m :=
\begin{cases}
\min\!\left(1,\dfrac{Q_m}{P_m}\right), & P_m>0,\\
1, & P_m=0.
\end{cases}
$$

按分配式（2），将未被负残差抵消的部分按正残差比例分回各智能体：

$$
\begin{aligned}
\widetilde d_{i,m} &:= (1-\rho_m)[d_{i,m}]_+,\\
\sum_i\widetilde d_{i,m} &= \left[\sum_i d_{i,m}\right]_+.
\end{aligned}
$$

每个智能体用于任务门控的非负违反量定义为式（3）：

$$
c_{i,m} :=
\begin{cases}
\max\!\left\{\widetilde d_{i,m},
\left[v_{i,m}^{+}/\Delta t\right]_+\right\}, & x\in\mathcal S,\\
[d_{i,m}]_+, & x\notin\mathcal S.
\end{cases}
$$

在 $\mathcal S$ 外恢复原 DGPPO 判据，避免要求下一步一步回到安全集。智能体 $i$ 的任务优势仅在自己的所有通道均无违反时保留：

$$
g_i := \mathbf{1}\bigl\{c_{i,m}=0,\ \forall m\bigr\}.
$$

其他智能体的任务优势可独立保留。在 $x\in\mathcal S$ 时，**所有**智能体的门控同时打开，当且仅当式 (1) 成立；单个 $g_i=1$ 不表示整个转移满足式 (1)。

安全惩罚保留原 DGPPO 的裕量 $\epsilon:=\texttt{cbf\_eps}$：

$$
p_{i,m} :=
\begin{cases}
\min\!\left\{[c_{i,m}+\epsilon]_+,
[d_{i,m}+\epsilon]_+\right\}, & x\in\mathcal S,\\
[d_{i,m}+\epsilon]_+, & x\notin\mathcal S.
\end{cases}
$$

每个智能体将 $\max_m p_{i,m}$ 乘以原有安全权重，再与门控后的任务优势合入 actor 更新。$\epsilon$ **只进入惩罚，不进入零违反门控**；取 `min` 保证有裕量时，同一样本的局部惩罚仍不会超过原 DGPPO。门控 $g_i$ 与惩罚 $p_{i,m}$ 都由同一个补偿后违反量 $c_{i,m}$ 定义，构成一项完整的策略更新改进；单独替换惩罚只是机制消融。按正残差比例分摊只是信用分配规则，并非式 (1) 唯一要求的分配。

在 $x\in\mathcal S$ 且 $0<\kappa<1$ 时，

$$
\left[\frac{v_{i,m}^{+}}{\Delta t}\right]_+
\le [d_{i,m}]_+,
\qquad
0\le c_{i,m}\le[d_{i,m}]_+.
$$

在安全集外，$c_{i,m}=[d_{i,m}]_+$。因此，**固定相同采样转移和相同证书**时，新方案逐元素安全惩罚不增；原 DGPPO 允许任务更新的样本在新方案中仍允许。这是关于训练信号的代数性质，不能推出训练后策略的真实 cost 不增。

## 3. 实现范围与待验证条件

当前实现只替换 actor 的安全优势计算；$V_h$ 的 rollout 监督、价值网络、PPO 更新、奖励和安全权重调度沿用 DGPPO。全局 $P_m,Q_m$ 在集中训练时计算，执行策略仍使用局部观测。代码按式 (2) 分配训练惩罚，不显式求解 $\beta$；也没有在线动作过滤或邻居边流补偿，因此式 (1) 的逐步执行前提尚未建立。

$V_h$ 是有限采样训练出的有符号 safety critic，尚无证书有效性或误差界。探索转移、策略变化、估计误差都可能改变残差；证书随训练更新时也不能把固定证书的不变性归纳直接用于训练过程。若要声称“通过补偿解除死锁”，还须找到原局部条件阻碍任务、式 (1) 存在可执行补偿动作的场景，并验证实际策略利用了这些动作。

当前 100k 的 [MPESpread 同场景评估](experiments.md)表明任务到达率高于原 DGPPO，但平均 cost 和碰撞轨迹数也更高。这个结果支持继续检验任务收益及安全代价，尚不支持物理安全保证。

## 4. 理论来源

[DGPPO](https://arxiv.org/html/2502.03640)提供有符号局部安全值函数和原策略更新。[s-CBF / D-PCBF](https://arxiv.org/html/2603.29560)启发了局部补偿思路，但原文的非负函数设定、安全及恢复结论不能直接搬到这里的有符号、学习型 $V_h$。其他组合证书构造见 [Lavaei 与 Frazzoli](https://arxiv.org/html/2208.03476#S4)、[Nejati 与 Zamani](https://drops.dagstuhl.de/entities/document/10.4230/LITES.8.2.6)及 [Jagtap 等](https://arxiv.org/html/2002.00257#S5)；它们不直接证明本实现的性质。
