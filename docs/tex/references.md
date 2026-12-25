# 参考文献与 BibTeX

按研究主题整理文献。表中的引用键对应文末的 BibTeX。本文所说的 s-CBF 专指 Structured Control Barrier Functions。项目的定义和推导见[正文](st-theory-framework.md)与[证明](st-theory-proofs.md)。

## 经典与离散时间 CBF

| 引用键 | 文献 | 研究内容 |
|---|---|---|
| `ames2017cbf` | Ames et al., *IEEE TAC* 2017 | 连续时间 CBF-QP 统一安全与性能 |
| `agrawal2017discrete` | Agrawal & Sreenath, *RSS* 2017 | 离散时间 CBF 衰减条件 $h(x^+) \ge (1-\kappa)h(x)$ |
| `dawson2023survey` | Dawson, Gao, Fan, *IEEE T-RO* 2023 | 神经 Lyapunov/Barrier/Contraction 证书综述 |

## 结构化控制与组合证书

| 引用键 | 文献 | 研究内容 |
|---|---|---|
| `jokic2009decentralized` | Jokić & Lazar, *ACC* 2009 | 提出 **Structured CLF**，用子系统间松弛项求和非正放宽逐子系统单调递减 |
| `conte2016distributed` | Conte, Jones, Morari, Zeilinger, *Automatica* 2016 | 结构化终端 Lyapunov 函数与分布式协作 MPC 综合 |
| `wabersich2023pcbf` | Wabersich & Zeilinger, *IEEE TAC* 2023 | 单智能体非负 **PCBF** 与可恢复安全滤波器 |
| `ohnemus2026dpcbf` | Ohnemus, Didier, Aboudonia, Carron, Zeilinger, *arXiv:2603.29560* (2026) | 正式提出 **s-CBF**（非负 $h_\ell \ge 0$、局部松弛 $\beta_\ell$、$\sum_\ell \beta_\ell \le 0$）与 **D-PCBF** |
| `jagtap2020compositional` | Jagtap, Swikir, Zamani, *arXiv:2002.00257* (2020) | 互联离散时间系统的小增益组合 CBF 构造 |
| `nejati2022dissipativity` | Nejati & Zamani, *LITES* 2022 | 基于耗散性理论组合构造随机混合系统屏障证书 |
| `lavaei2022compositional` | Lavaei & Frazzoli, *arXiv:2208.03476* (2022) | 马尔可夫切换互联随机系统的存储/屏障证书组合 |

## 图控制障碍函数与多智能体学习

| 引用键 | 文献 | 研究内容 |
|---|---|---|
| `zhang2025gcbfplus` | Zhang, So, Garg, Fan, *IEEE T-RO* 2025 (`arXiv:2401.14554`) | **GCBF+**：图神经网络参数化多智能体 CBF，支持动态邻域与 LiDAR |
| `zhang2025dgppo` | Zhang, So, Black, Fan, *ICLR* 2025 (`arXiv:2502.03640`) | **DGPPO**：无模型离散图 CBF + 确定性 rollout 学有符号 $V_h$ + 逐 agent 门控/惩罚 PPO |
| `gadipudi2026distilling` | Gadipudi, Sojoudi, Tomlin, [arXiv:2611.19190](https://arxiv.org/abs/2611.19190) (2026) | 训练期安全滤波器蒸馏、残差二阶矩与部署碰撞概率 |
| `zhang2024scalmappol` | Zhang et al., *NeurIPS* 2024 | **Scal-MAPPO-L**：可扩展约束策略优化安全 MARL |

## 约束策略优化与安全估计

| 引用键 | 文献 | 研究内容 |
|---|---|---|
| `yang2020pcpo` | Yang et al., *ICLR* 2020 | **PCPO**：先做任务更新，再最小投影回安全约束集 |
| `yang2022cup` | Yang et al., *NeurIPS* 2022 | **CUP**：基于 GAE surrogate 的一阶约束更新投影 |
| `gu2024pcrpo` | Gu et al., *AAAI* 2024 (`arXiv:2405.01677`) | **PCRPO**：从梯度冲突与软切换视角平衡回报与安全 |
| `kim2025comoga` | Kim et al., *ICLR* 2025 (`arXiv:2403.00282`) | **CoMOGA**：冲突规避梯度聚合，把目标进展纳入局部约束 |
| `yao2024grads` | Yao et al., *L4DC* 2024 | **GradS**：多约束安全 RL 梯度整形 |
| `chow2018risk` | Chow et al., *JMLR* 2018 | 百分位/概率风险约束的轨迹策略梯度 |
| `bharadhwaj2021csc` | Bharadhwaj et al., *ICLR* 2021 (`arXiv:2010.14497`) | **CSC**：保守安全 Critic + 执行期动作过滤 |
| `yang2023conformal` | Yang, Pappas, Mangharam, Lindemann, *CDC* 2023 (`arXiv:2304.00194`) | 感知不确定性的 Conformal 校准 + 鲁棒 CBF |
| `gibbs2024conformal` | Gibbs & Candès, *JMLR* 2024 | 分布偏移下的在线 Conformal 推断 |

## 恢复策略与时间信用分配

| 文献 | 研究内容 |
|---|---|
| [Low & Kumar, Safe Reinforcement Learning with Learned Non-Markovian Safety Constraints](https://arxiv.org/abs/2405.03005) | 从带安全标签的轨迹训练安全模型，评估部分轨迹的贡献，并优化受约束策略。 |
| [Gelo et al., Redistribution-based Cost Inference Improves Sparse Safe Offline RL](https://arxiv.org/abs/2608.12306) | 将首次不安全时的稀疏停止反馈分解为逐步成本。作者在回报等价条件下论证 CMDP 可行策略集与最优拉格朗日值保持。 |
| [Mesnard et al., Counterfactual Credit Assignment in Model-Free Reinforcement Learning, ICML 2021](https://proceedings.mlr.press/v139/mesnard21a.html) | 以未来信息构造条件价值基线或 critic，限制事后特征所携带的动作信息以控制偏差。 |
| [Probabilistic policy gradients](https://arxiv.org/abs/2210.00596) · [GradS](https://proceedings.mlr.press/v242/yao24a.html) | 轨迹安全概率梯度与多约束梯度整形。 |
| [Recovery RL](https://arxiv.org/abs/2010.15920) · [SafeExplorer](https://arxiv.org/abs/2607.08925) | 独立恢复策略及其介入后的采样偏差。 |
| [SafeDiSTL](https://arxiv.org/abs/2610.13737) · [LiRA](https://arxiv.org/abs/2610.07491) | 时序逻辑下的动作责任分配与多智能体共享乘子。 |

## BibTeX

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

@misc{gadipudi2026distilling,
  title={Distilling Safety Filters for Filter-free Multi-agent {RL}},
  author={Gadipudi, Srikar Babu and Sojoudi, Somayeh and Tomlin, Claire J.},
  year={2026},
  eprint={2611.19190},
  archivePrefix={arXiv},
  url={https://arxiv.org/abs/2611.19190}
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
