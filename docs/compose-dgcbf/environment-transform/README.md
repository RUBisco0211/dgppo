# 环境支持范围与选型

## 哪些环境可以直接比较？

以下按[环境注册表](../../../dgppo/env/__init__.py)与 [Compose 支持列表](../../../dgppo/algo/compose_dgppo.py)的交集整理。表中区分代码支持与[已有实验](../results.md)。环境名称多于任务类型时，地图、人数和动力学变体分别标注。

| 系列 | 两种方法共用的环境 | 已记录的对照 |
|---|---|---|
| [MPE](mpe-environment-provenance.md) | MPESpread、MPETarget、MPELine、MPEFormation、MPECorridor | 前四项有 DGPPO 与 Compose 的对照。Spread 和 Target 另有 [Recovery 评估](../experiments.md) |
| LiDAR | LidarSpread、LidarTarget、LidarLine、LidarBicycleTarget | 本目录没有这组正式对照。MPE 的结果不能作为 LiDAR 的复现 |
| [CAMAR](../../../dgppo/env/camar/) | CamarRandomGrid、CamarCorridor、CamarCrossroads、CamarDiffDriveRandomGrid | RandomGrid 有三种子消融。其余变体只列代码支持，见[环境测试](../../../tests/test_camar_env.py) |

`MPEConnectSpread`、`VMASReverseTransport` 和 `VMASWheel` 通过了环境注册，但不在 Compose 支持列表内。VMAS 中共享物体的约束需要单独处理，将同一个全局值复制给每个智能体会重复计入团队总量。

## 新环境接入检查

1. **动作与观测。** 使用相同范围的连续动作，并在构造 [GraphsTuple](../../../dgppo/env/base.py) 时保留原环境的可见范围、身份和角色限制。两种算法使用相同信息。
2. **任务与安全。** 明确团队标量奖励。按智能体、通道返回有符号约束，正值代表违规。区分环境碰撞罚、接触力、执行时安全过滤和独立约束。必要接触或取物行为不能一律计为碰撞。
3. **时间与边界。** 标明一次策略决策对应的物理步长、反馈是在动作前还是动作后返回，以及是否检查子步碰撞。核对 `0 < alpha * dt < 1`、固定轨迹长度和 RNN 分段。中途重置时，恢复窗口不能跨回合。
4. **评估。** 共用地图、场景、动作变换、初始条件、终止规则和评估预算。分别记录任务完成、碰撞、无碰撞完成和逐智能体安全率。区分同密度扩展和固定区域增加人数。

## 候选环境

以下是 2026-12-10 的源码审查摘要。只有上表列出了本地两种方法共同支持的环境。候选项的适配工作量没有经过训练验证。

| 研究问题 | 来源 | 主要工作 |
|---|---|---|
| 三维导航和非完整动力学 | [GCBF+](https://github.com/MIT-REALM/gcbfplus/tree/fb449907bdbf981aa10f0edfecca02663ddc8037) | 保留逐机器人几何信息，重构有符号约束。原有安全掩码与标量代价不足以直接做局部补偿 |
| 多种协作任务 | [JaxRobotarium](https://github.com/GT-STAR-Lab/JaxRobotarium/tree/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios) | 用连续动作模式并关闭内置 `barrier_fn`。分别构造逐机器人碰撞与边界约束，保留角色信息和隐藏目标规则 |
| 拥挤让行与协作运输 | [VMAS](https://github.com/proroklab/VectorizedMultiAgentSimulator/tree/9658bc56e886f96e4b62033e5df009eccb92122b) | 原版使用 PyTorch。移植至[本地 Physax](../../../dgppo/env/vmas/physax/)需核对墙体接触、几何间距、动力学和时间尺度 |
| 部分观测导航 | [JaxMARL](https://github.com/bold-lab-ai/JaxMARL/tree/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f) | JaxNav 需适配差速控制和局部观测。SimpleSpread 的目标覆盖与已有 MPESpread 重叠 |
| 闭环交通或电网调度 | [Waymax](https://github.com/waymo-research/waymax/tree/a64dfec9be8576b60d9cecc94f406d9812d4a7d0)、[PowerZooJax](https://github.com/powerzoojax/PowerZooJax/tree/6aed5fd89c07718941538a69068cd5818784332c) | 前者要从逐车指标构造有符号几何量，后者要处理异构动作和全局约束归属 |

### JaxRobotarium 的任务差异

| 原始任务 | 新增实验内容 | 本地两方法的适配判断 |
| --- | --- | --- |
| Discovery | 侦察机器人发现目标，再由另一角色完成标记 | 主套件候选；保留未发现目标隐藏规则及角色观测 |
| Foraging | 具有不同等级的机器人汇合，使等级之和满足采集要求 | 主套件候选；资源需要近距离合作，不能把资源本身当障碍 |
| MaterialTransport | 不同速度/容量机器人在两个装载区与卸载区间分配运输 | 主套件候选；进区自动逻辑装卸，没有额外离散交互 |
| Warehouse | 不同角色在指定区域装卸，反复运送形成交叉交通 | 主套件候选；与上一任务都属于物流，但装卸规则与角色分工不同 |
| PredatorPrey | 多机器人协作追捕由启发式控制的移动目标 | 主套件候选；目标是可标记对象，不能混入避障 cost |
| ArcticTransport | 侦察者提供局部地形信息，冰/水能力不同的机器人穿越地形 | 修复后纳入，目标第六任务；固定四机器人，continuous decoder 的地形索引需修复 |
| Navigation | 各自到预先指定目标 | 只作共用接口与动力学的辅助核验，不作为新增主要任务；原生观测无邻居信息 |
| Continuous-RWARE | 有请求、取放和载货路径限制的连续空间货架配送 | 暂缓；名称不代表已有纯连续动作，取放实际绑定离散动作编号 |

### VMAS 的候选任务

| 优先级 | 环境 | 适合回答的实验问题 | 安全约束设计 | 当前接入状态 |
|---|---|---|---|---|
| 第一批 | GiveWay | 狭窄通道中是否能学会让行，减少安全策略停滞 | 每个 agent 对其他 agent、墙的距离 | 两种算法均需新增环境；固定 2 agents |
| 第一批 | Passage | 多机器人拥挤过门时的成功率、安全与通行效率 | 每个 agent 的碰撞、墙/门框间距 | 两种算法均需新增环境；官方固定 5 agents |
| 第一批扩展 | MultiGiveWay | 交汇空间的多人让行与局部安全互补 | 每个 agent 的碰撞、墙距；原墙碰撞罚被注释，需显式补齐 | 两种算法均需新增环境；官方实际固定 4 agents |
| 第二批 | Transport | 合作推重物时的接触协调，以及人数变化 | 可先使用 agent-agent 局部碰撞；机器人与箱的必要接触不能整体判为不安全 | 两种算法均需新增环境；共享箱体安全另行设计 |
| 可选对照 | Navigation | 可变人数的基本避碰与迁移 | agent-agent 距离，必要时边界距离 | 新环境；比现有 MPE/LiDAR 实验增加的物理任务差异较少 |
| 后续扩展 | JointPassage | 刚性连杆/偏置质量造成的强耦合合作过门 | agent、整杆、质量块的几何安全都应覆盖 | 新环境及 joint 物理支持；固定 2 agents；成本高 |

其他备选中，Dropout 的无接触设置和 Dispersion 的重叠初态都需要先说明安全定义。原始三份源码审查与候选排除清单可在提交 `a00e11a` 的 `docs/compose-dgcbf/environment-transform/` 回溯。
