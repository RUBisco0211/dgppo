# 文献脉络与引用清单（References & Literature Map）

> 本文件维护论文 Related Work 的结构化脉络、一手文献核查记录及可直接使用的 BibTeX 条目。  
> **维护原则**：只收录已核实一手来源（标题、作者、年份、会议/期刊或 arXiv 号）的条目；不编造页码或未验证的发表状态。

---

## 1. 核心理论血统图谱（Conceptual Lineage）

```mermaid
flowchart TD
    A["Classic CBF & Discrete CBF<br/>Ames et al. (TAC 2017)<br/>Agrawal & Sreenath (RSS 2017)"] --> B["Graph CBF & Model-Free Safe MARL<br/>GCBF+ (T-RO 2025)<br/>DGPPO (ICLR 2025)"]
    C["Structured CLF & Cooperative DMPC<br/>Jokic & Lazar (ACC 2009)<br/>Conte et al. (Automatica 2016)"] --> D["PCBF & Structured CBF (s-CBF)<br/>Wabersich & Zeilinger (TAC 2023)<br/>Ohnemus et al. (arXiv:2603.29560)"]
    E["Compositional Barrier Certificates<br/>Jagtap et al. (2020) / Nejati & Zamani (2022)<br/>Lavaei & Frazzoli (2022)"] --> D
    B --> F["Ours: Signed Compositional DGCBF<br/>(有符号显式补偿 -> 消元条件 -> 比例分配)"]
    D --> F
    G["Safe RL Policy Optimization & Critic Reliability<br/>PCPO / CUP / PCRPO / CoMOGA / GradS / Chow / CSC"] --> H["Ours Part II: Safety Refinement<br/>(参数步最小安全修正 / 事件约束 / Vh 一致性)"]
    F --> H
```

> **重要术语澄清**：缩写 “s-CBF” 在早期控制文献中偶被用于指代 *stochastic CBF* 或 *sampled-data CBF*。本文引用 Ohnemus et al. (2026) 时一律使用全称 **Structured Control Barrier Functions (s-CBFs)**，并将其“加性全局证书 + 局部松弛非正和”的数学根源追溯至 **Structured CLFs**（Jokić & Lazar, 2009; Conte et al., 2016）。

---

## 2. 分类文献对比表（按研究问题组织）

### 2.1 经典 CBF 与离散时间 CBF
| 引用键 | 文献 | 核心机制 | 与本文的关系 |
|---|---|---|---|
| `ames2017cbf` | Ames et al., *IEEE TAC* 2017 | 连续时间 CBF-QP 统一安全与性能 | CBF 基础定义与前向不变性背景引用 |
| `agrawal2017discrete` | Agrawal & Sreenath, *RSS* 2017 | 离散时间 CBF 衰减条件 $h(x^+) \ge (1-\kappa)h(x)$ | 本文及 DGPPO 离散残差形式 $r_{i,m} = v_{i,m}^+ - (1-\kappa)v_{i,m}$ 的经典源头 |
| `dawson2023survey` | Dawson, Gao, Fan, *IEEE T-RO* 2023 | 神经 Lyapunov/Barrier/Contraction 证书综述 | 学习型安全证书背景定位 |

### 2.2 Structured CLF → s-CBF 与组合屏障证书（本文核心理论源头）
| 引用键 | 文献 | 核心机制 | 本文借用什么 / 本质差异 |
|---|---|---|---|
| `jokic2009decentralized` | Jokić & Lazar, *ACC* 2009 | 提出 **Structured CLF**，用子系统间松弛项求和非正放宽逐子系统单调递减 | 局部补偿求和 $\sum_i \beta_i \le 0$ 思想的最早控制理论源头 |
| `conte2016distributed` | Conte, Jones, Morari, Zeilinger, *Automatica* 2016 | 结构化终端 Lyapunov 函数与分布式协作 MPC 综合 | s-CBF 线性综合直接继承的经典文献 |
| `wabersich2023pcbf` | Wabersich & Zeilinger, *IEEE TAC* 2023 | 单智能体非负 **PCBF** 与可恢复安全滤波器 | `arXiv:2603.29560` 的非负 CBF 定义源头；与本文有符号 $V_h$ 形成鲜明对照 |
| `ohnemus2026dpcbf` | Ohnemus, Didier, Aboudonia, Carron, Zeilinger, *arXiv:2603.29560* (2026) | 正式提出 **s-CBF**（非负 $h_\ell \ge 0$、局部松弛 $\beta_\ell$、$\sum_\ell \beta_\ell \le 0$）与 **D-PCBF** | **直接灵感来源**；差异在于原论文依赖已知模型、非负函数与在线分布式优化，而本文面向无模型学习型**有符号**证书，必须新增 $\beta_{i,m} \le -(1-\kappa)v_{i,m}$ 并做 CTDE 消元分配 |
| `jagtap2020compositional` | Jagtap, Swikir, Zamani, *arXiv:2002.00257* (2020) | 互联离散时间系统的小增益组合 CBF 构造 | 控制理论平行脉络：组合证书构造背景 |
| `nejati2022dissipativity` | Nejati & Zamani, *LITES* 2022 | 基于耗散性理论组合构造随机混合系统屏障证书 | 控制理论平行脉络：加性/耗散性组合背景 |
| `lavaei2022compositional` | Lavaei & Frazzoli, *arXiv:2208.03476* (2022) | 马尔可夫切换互联随机系统的存储/屏障证书组合 | 控制理论平行脉络（sum-type 组合）；均依赖已知动力学与 SOS 求解 |

### 2.3 神经图 CBF 与安全 MARL（本文直接基线与实验领域）
| 引用键 | 文献 | 核心机制 | 本文借用什么 / 本质差异 |
|---|---|---|---|
| `zhang2025gcbfplus` | Zhang, So, Garg, Fan, *IEEE T-RO* 2025 (`arXiv:2401.14554`) | **GCBF+**：图神经网络参数化多智能体 CBF，支持动态邻域与 LiDAR | 图 CBF 架构先驱，但依赖已知动力学/标称控制结构 |
| `zhang2025dgppo` | Zhang, So, Black, Fan, *ICLR* 2025 (`arXiv:2502.03640`) | **DGPPO**：无模型离散图 CBF + 确定性 rollout 学有符号 $V_h$ + 逐 agent 门控/惩罚 PPO | **本文直接基线与代码框架**；本文突破其逐智能体刚性残差约束 $r_{i,m} \le 0$，并处理共享参数下的安全-任务更新冲突 |
| `zhang2024scalmappol` | Zhang et al., *NeurIPS* 2024 | **Scal-MAPPO-L**：可扩展约束策略优化安全 MARL | 安全 MARL 对比文献；其顺序更新与局部性假设不能直接照搬到共享 GNN 参数 |

### 2.4 约束策略优化、梯度修正与安全 Critic 可靠性（Part II 安全优化支撑）
| 引用键 | 文献 | 核心机制 | 可借用点 / 不能照搬之处 |
|---|---|---|---|
| `yang2020pcpo` | Yang et al., *ICLR* 2020 | **PCPO**：先做任务更新，再最小投影回安全约束集 | 借用“最小修改候选步”思想；原对象为 CMDP 期望约束而非组合 CBF 信号 |
| `yang2022cup` | Yang et al., *NeurIPS* 2022 | **CUP**：基于 GAE surrogate 的一阶约束更新投影 | 借用一阶 surrogate 投影与策略距离视角；误差项须按本文重推 |
| `gu2024pcrpo` | Gu et al., *AAAI* 2024 (`arXiv:2405.01677`) | **PCRPO**：从梯度冲突与软切换视角平衡回报与安全 | 借用任务/安全梯度冲突诊断视角；不能仅凭梯度夹角或机械 PCGrad 证有效 |
| `kim2025comoga` | Kim et al., *ICLR* 2025 (`arXiv:2403.00282`) | **CoMOGA**：冲突规避梯度聚合，把目标进展纳入局部约束 | 启发本文路线一的显式任务进展预算 $\eta$；其表格型结论不覆盖 GNN/RNN |
| `yao2024grads` | Yao et al., *L4DC* 2024 | **GradS**：多约束安全 RL 梯度整形 | 多安全通道冲突优化参考 |
| `chow2018risk` | Chow et al., *JMLR* 2018 | 百分位/概率风险约束的轨迹策略梯度 | 路线二轨迹碰撞事件概率梯度 $R(\theta)$ 的理论参考 |
| `bharadhwaj2021csc` | Bharadhwaj et al., *ICLR* 2021 (`arXiv:2010.14497`) | **CSC**：保守安全 Critic + 执行期动作过滤 | 启发误差与策略变化联合分析；不直接替换为独立风险动作价值网络 |
| `yang2023conformal` | Yang, Pappas, Mangharam, Lindemann, *CDC* 2023 (`arXiv:2304.00194`) | 感知不确定性的 Conformal 校准 + 鲁棒 CBF | 启发“先校准误差再传播至约束”的长期理论范式 |
| `gibbs2024conformal` | Gibbs & Candès, *JMLR* 2024 | 分布偏移下的在线 Conformal 推断 | 启发策略演化下持续复核误差覆盖的边界条件 |

> 注：旧调研与 critic 文献核查已从当前方案目录移除，按 [历史简记](../failed-attempts/README.md) 中的提交 `57192cf` 回溯；还调研了 3 篇较新预印本（USC `arXiv:2510.18478`、RSGF-RL 扩展 `arXiv:2611.19616`、CCPO `arXiv:2611.25426`），如需写入正式论文，须在投稿前二次核查其完整作者列表与正式发表状态（见 [todo.md](todo.md)）。

### 2.5 安全事件的时间信用分配与事后信息

| 一手文献 | 已覆盖的机制 | 对组合 DGCBF 的启示 |
|---|---|---|
| [Low & Kumar, Safe Reinforcement Learning with Learned Non-Markovian Safety Constraints](https://arxiv.org/abs/2405.03005) | 从带安全标签的轨迹训练安全模型，评估部分轨迹的贡献，并优化受约束策略。 | 对历史片段分配安全责任已有先例。本项目可直接分析同通道的证书裕度变化，无需另训轨迹安全模型。 |
| [Gelo et al., Redistribution-based Cost Inference Improves Sparse Safe Offline RL](https://arxiv.org/abs/2608.12306) | 将首次不安全时的稀疏停止反馈分解为逐步成本。作者在回报等价条件下论证 CMDP 可行策略集与最优拉格朗日值保持。 | 首次违规向前分摊、总量守恒都不足以单独支撑创新。其等价结论不能直接推广到逐步证书条件、门控或裁剪后的 PPO 更新。 |
| [Mesnard et al., Counterfactual Credit Assignment in Model-Free Reinforcement Learning, ICML 2021](https://proceedings.mlr.press/v139/mesnard21a.html) | 以未来信息构造条件价值基线或 critic，限制事后特征所携带的动作信息以控制偏差。 | 若把依赖当前动作的未来碰撞作为基线，应重新证明无偏性。若只用它定义训练代理损失，应明确其目标及偏差，不能将相关性解释为动作的因果责任。 |

**本项目的鉴别实验建议**　在相同碰撞窗口、相同总权重下，比较均匀回传、按时间衰减、按同一智能体同一通道的补偿使用量分摊。另将补偿记录在窗口内打乱，检查收益能否归因于补偿与后续风险之间的时间关系。比较时单列无补偿事件和窗口被截断的事件，避免把无法覆盖的碰撞从分母中移除。

### 2.6 组合补偿与预警后的避险能力（研究问题，尚未验证）

| 一手来源 | 已有方法及与本项目的边界 |
|---|---|
| [DGPPO](https://arxiv.org/abs/2502.03640) · [Structured CBF](https://arxiv.org/html/2603.29560v1) | 前者学习离散图证书与分散策略，后者研究结构化补偿。项目的有符号条件和逐智能体分配见[主方法](../compositional-dgcbf.md)。 |
| [Probabilistic policy gradients](https://arxiv.org/abs/2210.00596) · [GradS](https://proceedings.mlr.press/v242/yao24a.html) | 整条轨迹保持安全的概率梯度、多约束梯度整形均有先例。需要证明分阶段控制解决了总梯度掩盖的具体问题。 |
| [Recovery RL](https://arxiv.org/abs/2010.15920) · [SafeExplorer](https://arxiv.org/abs/2607.08925) | 前者使用独立恢复策略，后者处理恢复策略介入后的混合采样偏差。这里保持单一执行策略，通过训练时的历史事件划分决策。 |
| [SafeDiSTL](https://arxiv.org/abs/2610.13737) · [LiRA](https://arxiv.org/abs/2610.07491) | 前者利用可微动力学和时序逻辑分配动作责任，后者学习共享乘子的份额。现有条件只支持从实际轨迹估计策略敏感度，补偿额本身没有因果含义。 |

**本地动机。** 在 c447754 的 CamarRandomGrid V4 冻结诊断中，训练 seed 1、100000、评估 seed 9012、128 条配对轨迹。用 Compose 自身任一通道首次正 Vh 分组。初始即预警的 10 条中 Compose 碰撞 10 条，DGPPO 在对应初始场景碰撞 0 条。先有额外放行再预警的 28 条中分别碰撞 20、3 条，未提前额外放行且非初始预警的 3 条中为 2、1 条，未在首次碰撞前或轨迹结束前预警的 87 条为 0、8 条。额外放行指在固定轨迹上 Compose 开门且原局部判据未通过，按团队统计，不要求与后续碰撞属于同一智能体。事后分组受策略和证书影响，不能据此推断干预效果。原始记录在本机工作树 `compose-audit/dgppo` 下的 `first_warning.json`、`report.json` 和 `scripts/first_warning.py`，未纳入仓库。

**建议研究的辨别问题。** 更新是否通过减少进入危险历史的频率，掩盖了同一类历史上的后续避险能力退化？在同一份随机策略数据上，固定旧证书与历史编码规则。用动作前可知的事件把决策分为尚未额外放行、已经额外放行但尚未首次预警、首次预警及以后。预警优先，触发额外放行的动作归入前一段。初始预警直接进入末段。该分段记录首次事件，预警解除后也保留末段标记，需检查重复预警的影响。

令 $F$ 为时域内任一实际正 cost 事件，$T$ 为首次正 cost 对应状态时间，未碰撞时取时域末端。按本仓库当前状态反馈时序，$a_T$ 不产生 $h_T$。为三个阶段临时引入独立参数副本 $\theta_k$，仅用于定义偏导，实际网络共享。若环境和初始分布独立于参数，轨迹似然可微且支持集固定，记 $z_t$ 为阶段，则在各副本相等时

$$
g_k=\partial_{\theta_k}P(F)=
\mathbb E\left[\mathbf 1_F\sum_{t<T}\mathbf 1\{z_t=k\}
\sum_i\nabla_\theta\log\pi_\theta(a_{i,t}\mid H_{i,t})\right],
\qquad \nabla_\theta P(F)=\sum_k g_k.
$$

这里假设给定历史时联合策略可分解，包含 RNN 的完整历史依赖。最后一项对应保持首次预警入口历史分布固定，仅改变预警后的策略。分段求和本身仍是已有的事件梯度。候选机制是在原 Compose 更新上，分别限制总碰撞风险和固定入口下的后续风险上升，检查是否应单列补偿后的决策。只在总梯度与分段梯度存在可重复的抵消、且分段有足够样本时考虑实施。梯度点积仅描述局部变化，有限更新、PPO 裁剪、截断历史、估计噪声及确定性部署均需另行验证。

**最低成本的证伪。** 在随机 rollout 上用独立批次估计上述方向与实际参数增量的内积，按 episode 重采样。对照总事件梯度、仅按预警分段、再加入额外放行分段，以及保持阶段长度分布的随机切分。若补偿分段无额外信息，不主张组合机制贡献。后续看碰撞率、完成率、无碰撞完成率、严重尾部与运动量，另报初始预警及漏报。若确定性与随机轨迹预警分布差异过大，先审计 Vh 查询口径。

---

## 3. 已核验 BibTeX 清单（可直接导入 `references.bib`）

```bibtex
% === 1. Classic CBF & Discrete CBF ===
@article{ames2017cbf,
  title={Control Barrier Function Based Quadratic Programs for Safety Critical Systems},
  author={Ames, Aaron D. and Xu, Xiangru and Grizzle, Jessy W. and Tabuada, Paulo},
  journal={IEEE Transactions on Automatic Control},
  volume={62},
  number={8},
  pages={3861--3876},
  year={2017}
}

@inproceedings{agrawal2017discrete,
  title={Discrete Control Barrier Functions for Safety-Critical Control of Discrete Systems with Application to Bipedal Robot Navigation},
  author={Agrawal, Ayush and Sreenath, Koushil},
  booktitle={Robotics: Science and Systems (RSS)},
  year={2017}
}

@article{dawson2023survey,
  title={Safe Control With Learned Certificates: A Survey of Neural Lyapunov, Barrier, and Contraction Methods for Robotics and Control},
  author={Dawson, Charles and Gao, Sicun and Fan, Chuchu},
  journal={IEEE Transactions on Robotics},
  year={2023}
}

% === 2. Structured CLF, PCBF, s-CBF & Compositional Barrier Certificates ===
@inproceedings{jokic2009decentralized,
  title={On Decentralized Stabilization of Discrete-Time Nonlinear Systems},
  author={Joki{\'c}, Andrej and Lazar, Mircea},
  booktitle={Proceedings of the American Control Conference (ACC)},
  pages={5777--5782},
  year={2009}
}

@article{conte2016distributed,
  title={Distributed Synthesis and Stability of Cooperative Distributed Model Predictive Control for Linear Systems},
  author={Conte, Christian and Jones, Colin N. and Morari, Manfred and Zeilinger, Melanie N.},
  journal={Automatica},
  volume={69},
  pages={117--125},
  year={2016}
}

@article{wabersich2023pcbf,
  title={Predictive Control Barrier Functions: Enhanced Safety Mechanisms for Learning-Based Control},
  author={Wabersich, Kim P. and Zeilinger, Melanie N.},
  journal={IEEE Transactions on Automatic Control},
  year={2023}
}

@article{ohnemus2026dpcbf,
  title={Distributed Predictive Control Barrier Functions: Towards Scalable Safety Certification in Modular Multi-Agent Systems},
  author={Ohnemus, Jonas and Didier, Alexandre and Aboudonia, Ahmed and Carron, Andrea and Zeilinger, Melanie N.},
  journal={arXiv preprint arXiv:2603.29560},
  year={2026}
}

@article{jagtap2020compositional,
  title={Compositional Construction of Control Barrier Functions for Interconnected Control Systems},
  author={Jagtap, Pushpak and Swikir, Abdalla and Zamani, Majid},
  journal={arXiv preprint arXiv:2002.00257},
  year={2020}
}

@article{nejati2022dissipativity,
  title={From Dissipativity Theory to Compositional Construction of Control Barrier Certificates},
  author={Nejati, Ameneh and Zamani, Majid},
  journal={Leibniz Transactions on Embedded Systems (LITES)},
  volume={8},
  number={2},
  pages={06:1--06:17},
  year={2022},
  doi={10.4230/LITES.8.2.6}
}

@article{lavaei2022compositional,
  title={Compositional Controller Synthesis for Interconnected Stochastic Systems with Markovian Switching},
  author={Lavaei, Abolfazl and Frazzoli, Emilio},
  journal={arXiv preprint arXiv:2208.03476},
  year={2022}
}

% === 3. Neural Graph CBF & Safe MARL ===
@article{zhang2025gcbfplus,
  title={GCBF+: A Neural Graph Control Barrier Function Framework for Distributed Safe Multi-Agent Control},
  author={Zhang, Songyuan and So, Oswin and Garg, Kunal and Fan, Chuchu},
  journal={IEEE Transactions on Robotics},
  volume={41},
  pages={1533--1552},
  year={2025}
}

@inproceedings{zhang2025dgppo,
  title={Discrete GCBF Proximal Policy Optimization for Multi-Agent Safe Optimal Control},
  author={Zhang, Songyuan and So, Oswin and Black, Mitchell and Fan, Chuchu},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  note={arXiv:2502.03640}
}

@inproceedings{zhang2024scalmappol,
  title={Scalable Constrained Policy Optimization for Safe Multi-Agent Reinforcement Learning},
  author={Zhang, Lijun and Li, Lin and Wei, Wei and Song, Huizhong and Yang, Yaodong and Liang, Jiye},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2024}
}

% === 4. Constrained Policy Optimization, Gradient Refinement & Critic Reliability ===
@inproceedings{yang2020pcpo,
  title={Projection-Based Constrained Policy Optimization},
  author={Yang, Tsung-Yen and Rosca, Justinian and Narasimhan, Karthik and Ramadge, Peter J.},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2020}
}

@inproceedings{yang2022cup,
  title={Constrained Update Projection Approach to Safe Policy Optimization},
  author={Yang, Long and Ji, Jiaming and Dai, Juntao and Zhang, Linrui and Zhou, Binbin and Li, Pengfei and Yang, Yaodong and Pan, Gang},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2022}
}

@inproceedings{gu2024pcrpo,
  title={Balance Reward and Safety Optimization for Safe Reinforcement Learning: A Perspective of Gradient Manipulation},
  author={Gu, Shangding and Sel, Bilgehan and Ding, Yuhao and Wang, Lu and Lin, Qingwei and Jin, Ming and Knoll, Alois},
  booktitle={Proceedings of the AAAI Conference on Artificial Intelligence},
  year={2024},
  note={arXiv:2405.01677}
}

@inproceedings{kim2025comoga,
  title={Conflict-Averse Gradient Aggregation for Constrained Multi-Objective Reinforcement Learning},
  author={Kim, Dohyeong and Hong, Mineui and Park, Jeongho and Oh, Songhwai},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2025},
  note={arXiv:2403.00282}
}

@inproceedings{yao2024grads,
  title={Gradient Shaping for Multi-Constraint Safe Reinforcement Learning},
  author={Yao, Yihang and Liu, Zuxin and Cen, Zhepeng and Huang, Peide and Zhang, Tingnan and Yu, Wenhao and Zhao, Ding},
  booktitle={Learning for Dynamics and Control Conference (L4DC)},
  year={2024}
}

@article{chow2018risk,
  title={Risk-Constrained Reinforcement Learning with Percentile Risk Criteria},
  author={Chow, Yinlam and Ghavamzadeh, Mohammad and Janson, Lucas and Pavone, Marco},
  journal={Journal of Machine Learning Research},
  volume={18},
  number={167},
  pages={1--51},
  year={2018}
}

@inproceedings{bharadhwaj2021csc,
  title={Conservative Safety Critics for Exploration},
  author={Bharadhwaj, Homanga and Kumar, Aviral and Rhinehart, Nicholas and Levine, Sergey and Shkurti, Florian and Garg, Animesh},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2021},
  note={arXiv:2010.14497}
}

@inproceedings{yang2023conformal,
  title={Safe Perception-Based Control under Stochastic Sensor Uncertainty using Conformal Prediction},
  author={Yang, Shuo and Pappas, George J. and Mangharam, Rahul and Lindemann, Lars},
  booktitle={IEEE Conference on Decision and Control (CDC)},
  year={2023},
  note={arXiv:2304.00194}
}

@article{gibbs2024conformal,
  title={Conformal Inference for Online Prediction with Arbitrary Distribution Shifts},
  author={Gibbs, Isaac and Cand{\`e}s, Emmanuel J.},
  journal={Journal of Machine Learning Research},
  volume={25},
  number={162},
  pages={1--36},
  year={2024}
}
```
