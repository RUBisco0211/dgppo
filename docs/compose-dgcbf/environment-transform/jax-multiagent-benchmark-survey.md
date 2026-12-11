# 原生 JAX 多智能体 benchmark 调研

核查日期：2026-12-10。针对当前 DGPPO/Compose-DGCBF 的合作控制与安全研究，优先查看连续控制、多机器人导航；另列更广的 MARL 任务。以下根据官方仓库、文档和论文，不是本机性能测试或安装兼容性验证。本次未安装依赖、修改训练代码或启动实验。

状态补记（2026-12-11）：后续提交 `935de7d` 已加入[本地 CAMAR 适配层](../../../dgppo/env/camar/)及[检查用例](../../../tests/test_camar_env.py)。下文的工作量和“待适配”描述保留为 2026-12-10 的源码审查记录；当前实现状态与其他报告见[本目录索引](README.md)。

## 最新选型：以完整系列为单位，移除重复覆盖任务

用户已明确：不为增加环境名称而重复 MPESpread/SimpleSpread；新增 benchmark 尽量采用同一系列的多个有区别任务，不只挑一两个易接场景。因此，本文后面的“单任务接入工作量”仅保留作工程参考，**不再把 SimpleSpread 作为优先新增实验**。

SimpleSpread 与本地 MPESpread 都以“每个目标寻找最近智能体”衡量覆盖，差异主要是物理、动作/观测和奖励实现；不能因仿真后端不同计为一个新的协作任务。[本地 MPESpread](../../../dgppo/env/mpe/mpe_spread.py)、[JaxMARL SimpleSpread](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple_spread.py)。

**新增系列优先审核 JaxRobotarium：目标是 5 个首批任务、修复后扩到 6 个；八项原始任务均列出，不把未兼容项称为已接入。** 它们共用仿真、团队奖励形式和机器人碰撞/边界检测，可在一次共用适配后复用到多个协作任务。[原始场景库](https://github.com/GT-STAR-Lab/JaxRobotarium/tree/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios)、[共用环境基类](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/robotarium_env.py)。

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

任务说明见[官方场景文档](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/README.md)。上述五个首批候选只是源码兼容性判断，不表示已运行通过。

### 为什么适合共用一个适配层

- 五个首批候选均已有共享团队奖励；取 agent reward 的均值可恢复同一团队标量，无需重写任务奖励。MaterialTransport 和 Warehouse 的货物是逻辑 payload，不是多人共同推动的物理箱体，不会自动引入本地 VMAS 那类共享载荷安全通道。[MaterialTransport](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/material_transport.py)、[Warehouse](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/warehouse.py)。
- 共用安全部分可定义逐机器人碰撞与边界 signed cost，阈值与原始机器人尺寸/边界规则对齐；原全局碰撞次数不得直接复制成局部 cost。特殊任务对象按任务含义处理，保持“采集/标记所需接近”和“不安全机器人碰撞”的区别。[基类几何检测](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/robotarium_env.py)。
- 五个候选原生都有其他机器人的 pose 观测，图化比只有匿名 LiDAR 的环境更直接；仍须保留原观测的隐信息：未发现目标、payload、能力/角色是否可见、地形图可见范围均按原配置，不从完整 state 自动公开。[Discovery](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/discovery.py)、[Foraging](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/foraging.py)、[PredatorPrey](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/predator_prey.py)。

共用适配仍需一次完成：二维连续控制接口与范围、任务特有速度缩放、过滤器配置、图观测、signed cost、固定时域与随机 key、底层子步对应的真实决策时长、两方法注册。原论文使用 waypoint+position controller+barrier；当前两方法的裸策略比较应采用一致的连续无 barrier 设置，并明确命名为 **JaxRobotarium 连续控制安全扩展子集**，不能冒充原论文的控制配置或完整八任务成绩。[原论文配置与基类](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/robotarium_env.py)、[场景说明](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/README.md)。

各任务分别训练和评测，不默认要求一个策略跨全部任务通用。共用指标为任务原生指标、原回报、整轨迹无机器人碰撞/越界率、最小间距与违例比例，并按任务保留采集量、交付量、标记次数等指标；不把不同量纲的原奖励简单平均作总分。人数/地图/动力学变化归入任务内部泛化，不能当作新的协作任务数量。

### 两个不能略过的任务特例

ArcticTransport 的 `_cell_from_pos` 返回 `[row,col]`，continuous decoder 却以 `grid[cell_vector]` 取地形，选成多行而非一个 cell，接着与二维动作相乘存在形状问题。需对照 discrete decoder 的二维索引修复并运行验证后才计入套件；地形只改变移动速度，不是禁行障碍。[ArcticTransport](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/arctic_transport.py)。

RWARE 以原始 `action_idx==0` 触发取/还货，二维连续动作会产生与 N 维 payload 不同的条件形状；载货时禁止穿越占用货架的规则又位于 discrete decoder。直接换 continuous 会破坏原任务，不能为凑齐八任务删除取放或路径义务。若后续纳入，需要两方法共同支持离散/混合动作及原有载货规则，属于额外算法接口工作。[RWARE](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/rware.py)。

### 与避障、编队目标的关系

Robotarium 的上述任务主要新增协作机制，其现有安全挑战多为机器人相互避碰与边界，不是包含丰富实体障碍、推箱接触和编队控制的全套 benchmark。本地已有 MPEFormation/MPELine/LidarLine 可保留为编队系列；不额外移植同义任务。[本地环境](../../../dgppo/env/__init__.py)。

若优先要求同一外部系列同时覆盖更丰富的避障、群行和接触协作，VMAS 的 GiveWay/MultiGiveWay、Passage、Flocking、Discovery、Sampling、Transport 更贴近需求，但原版是 PyTorch，当前 JaxVMAS 不完整，必须走统一 JAX 场景移植路线；不属于最少补足工作的选项。GiveWay/MultiGiveWay 为同类任务的不同规模，不重复计作独立机制。详见[VMAS 既有审查](vmas-environment-survey.md)。

CAMAR 可以作为完整导航泛化 track（官方 12 个基础配置及跨地图/人数协议），但仍是 routing 任务的系列变体；GCBF+ 的五类系统主要是动力学变化，也不能充作五种新的协作任务。[CAMAR 协议](https://github.com/AIRI-Institute/CAMAR/blob/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58/protocols/README.md)、[GCBF+ 环境列表](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/README.md)。

## 候选库概览（原单任务筛选，供背景参考）

| 项目 / 任务集 | 场景与动作 | 对当前研究的价值 | 接入时的实质区别 |
| --- | --- | --- | --- |
| CAMAR | 连续平面多智能体寻路；全向力控制、差速速度控制、异构混合；随机障碍、迷宫、MovingAI 地图 | 导航、避碰、让行、地图/人数泛化；最值得首先评估的独立 benchmark 之一 | 有软接触排斥力；局部物体向量观测；没有 DGPPO 的独立 signed cost 返回 |
| JaxNav（JaxMARL 内） | 多差速机器人各自到目标；默认二维线/角速度动作，LiDAR 类观测 | 局部可观测导航、狭窄空间协同、未见地图泛化 | 运动学和观测均不同于 DGPPO MPE；碰撞会影响终止/移动状态 |
| JaxMARL MPE | Spread、Tag、Adversary、Speaker-Listener 等粒子任务；离散或连续动作 | 最接近标准 MPE 语义的 JAX 候选；覆盖、追逃、通信等 | 保留阻尼与软接触力；连续动作含方向分量，不是 DGPPO 的二维加速度 |
| JaxRobotarium | 多真实机器人相关的标准化协调任务，支持 Robotarium 部署 | 从简单粒子任务扩展到机器人协同与部署 | 论文配置包含控制器和避碰过滤器，不能把过滤后的安全性直接等同于策略安全性 |
| Jumanji SearchAndRescue | 多个搜索者在连续二维空间发现目标；旋转与加速动作 | 任务分配、覆盖与探索，提供不同于指定目标导航的任务 | 周期边界；默认目标是寻找未发现目标，不以碰撞安全为主要任务 |

各行依据见下文；表中的优先级属于针对本项目研究目标的判断，不是对算法表现的结论。

## CAMAR

固定版本 `f39f4c352f4036f6bb96a504ca6c0219b5f5ab58`，提交时间 2025-11-05。[官方 README](https://github.com/AIRI-Institute/CAMAR/blob/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58/README.md)、[论文](https://arxiv.org/abs/2508.12845)。

默认 `HolonomicDynamic` 以二维控制力驱动，有速度阻尼与软碰撞排斥力，先更新速度再更新位置。`DiffDriveDynamic` 接受线速度/角速度，另有 `MixedDynamic` 允许不同组采用不同动力学和尺寸。[动力学源码](https://github.com/AIRI-Institute/CAMAR/tree/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58/src/camar/dynamics)。

内置地图包括 random_grid、string_grid、batched_string_grid、labmaze_grid、movingai、caves_cont。局部观测截取最近的一定数量物体，生成相对物体向量和目标向量；默认不显式区分其他智能体与障碍。状态保存 `is_collision`、`num_collisions`、到目标时间；`step` 返回 obs/state/reward/done/info，没有独立 cost 字段。[地图源码](https://github.com/AIRI-Institute/CAMAR/tree/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58/src/camar/maps)、[environment.py](https://github.com/AIRI-Institute/CAMAR/blob/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58/src/camar/environment.py)。

它提供 Easy/Medium/Hard 三级评估，分别关注新起终点、新地图配置、未见 MovingAI 地图及人数；报告成功率、Flowtime、Makespan、Coordination 等。协议明确 random_grid 不保证所有任务可达，不能把成功率未到 100% 全部归因于策略。[官方评估协议](https://github.com/AIRI-Institute/CAMAR/blob/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58/protocols/README.md)。

若增加与 DGPPO 一样的几何安全 cost，应披露为安全扩展，保留双方相同的动力学、接触模型和任务奖励。用完整状态构造更丰富图观测会改变原始信息条件，不能默认为纯接口适配。这是基于上述源码与本地 [MPE 接口](../../../dgppo/env/mpe/base.py) 的工程判断。

## JaxMARL：JaxNav、MPE 与其他任务

固定版本 `3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f`，提交时间 2026-11-30。[官方 README](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/README.md)。

**JaxNav** 默认各机器人接收 200 条周围距离读数、自身线/角速度和目标距离/方向，默认连续动作是期望线速度/角速度，也支持 15 个离散动作；默认是带栅格障碍的几何导航，没有显式智能体通信。[JaxNav README](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/README.md)。源码区分智能体间和地图碰撞，包含碰撞罚、目标奖励、移动/终止状态，标准 step 无独立 cost 返回。[jaxnav_env.py](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/jaxnav_env.py)。

**MPE** 明确按 PettingZoo MPE 源码尽可能保持一致。九类包括 Simple、Push、Spread、Crypto、SpeakerListener、Tag、WorldComm、Reference、Adversary；另有合作追逃 FACMAC 变体。默认离散动作，连续动作也保留五个移动方向分量并按轴作差，不是 `(ax, ay)` 两维输入。[MPE ReadMe](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/ReadMe.md)。源码中有 damping、contact_force 和 collision force 计算，因此与本地无接触力的 MPE 有根本差异。[MPE simple.py](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py)。

JaxMARL 是一套库，JaxNav、MPE、SMAX 等是其中不同环境家族，不应在统计独立实现数量时重复计算。其他家族包括 Overcooked/OvercookedV2（合作分工）、Hanabi（部分可观测卡牌）、SMAX（SMAC 风格单位微操）、STORM/CoinGame（博弈）。它们适合泛 MARL 评估，但不是连续机器人避碰任务的直接替代。[环境列表](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/README.md)、[SMAX README](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/smax/README.md)。

**MABrax 需要单列维护限制。** 其任务将 Ant/HalfCheetah/Hopper/Humanoid/Walker 的关节分配给多个 agent；它并非多个独立机器人。当前该模块 README 明确标记 deprecated、待迁移 MJX，源码提示如需旧实现可使用 JaxMARL 0.2.0 之前版本。不能将其当成当前优先选用的新基准。[MABrax README](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mabrax/README.md)、[源码提示](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mabrax/mabrax_env.py)。

## JaxRobotarium、Gigastep 与 JaxVMAS

**JaxRobotarium** 固定版本 `6200711f6fb98015579af3e7a534bcfb8bcb69af`。它是 CoRL 2025 的多机器人仿真、学习与部署平台，八任务是 Navigation、Arctic Transport、Discovery、Foraging、Material Transport、Predator Prey、Continuous-RWARE、Warehouse。[官方 README](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/README.md)、[场景文档](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/README.md)、[论文出版页](https://proceedings.mlr.press/v305/jain25a.html)。

场景文档明确论文实验使用 waypoint，经 unicycle position controller 生成机器人速度指令，并启用 barrier 避碰；可用 `controller.barrier_fn=null` 关闭。`Controller.get_action` 实际调用 `self.barrier_fn(dxu, x, [])`，所以必须区分策略与安全过滤器的作用。[控制器与环境源码](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/robotarium_env.py)。

Navigation 默认观测仅自身 `(x,y,theta)` 和目标向量，没有其他机器人位置；其 info 将全局碰撞/边界违规计数复制给 agent，并非本地逐 agent 的 signed cost。关闭过滤器后，需要先判断策略信息是否足以学习避碰，不能将自动添加邻居观测视为无语义变化的适配。[Navigation](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/navigation.py)。连续控制路径也有源码接口细节需验证：文档称直接输入线/角速度、controller=null，但基类 continuous Box 声明与二维指令注释存在形状差异，本次未运行确认。[环境源码](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/robotarium_env.py)。

**Gigastep** 固定版本 `6288d650b1697ae6b201dcc7db9cbe0e07de37a2`，是 NeurIPS 2023 的原生 JAX 大规模三维异构团队 benchmark，包括战斗、追逃、waypoint 等，可用 RGB 或向量观测、连续或离散动作。其 288 场景来自任务、人数、观测、地图与动作的参数组合，不是 288 种独立机器人任务。[README](https://github.com/mlech26l/gigastep/blob/6288d650b1697ae6b201dcc7db9cbe0e07de37a2/README.md)、[场景生成](https://github.com/mlech26l/gigastep/blob/6288d650b1697ae6b201dcc7db9cbe0e07de37a2/gigastep/scenarios.py)。它的连续动作是 heading/dive/throttle，碰撞、越界会令 agent 死亡，无 DGPPO 风格独立安全 cost；适合扩展大规模/竞争式 MARL，合作导航相似度低于前述候选。[核心实现](https://github.com/mlech26l/gigastep/blob/6288d650b1697ae6b201dcc7db9cbe0e07de37a2/gigastep/gigastep_env.py)。

**JaxVMAS** 固定版本 `af44071b6b2cb9468c64936869986322d15fb2cf`，是社区 JAX/Equinox 移植，PyPI 版本 `0.0.1a1`。实际只有 Football 与 MPE Simple 场景；后者是单 agent、单 landmark 且关闭碰撞，并没有现成 Spread/Formation/Line/Navigation 多智能体任务集。它有接触与 joint 等物理基础，但当前更适合进一步移植场景，不能当成完整 VMAS 的直接替代。[README](https://github.com/jselvaraaj/JaxVMAS/blob/af44071b6b2cb9468c64936869986322d15fb2cf/README.md)、[场景目录](https://github.com/jselvaraaj/JaxVMAS/tree/af44071b6b2cb9468c64936869986322d15fb2cf/jaxvmas/scenario)、[Simple 源码](https://github.com/jselvaraaj/JaxVMAS/blob/af44071b6b2cb9468c64936869986322d15fb2cf/jaxvmas/scenario/mpe/simple.py)。

## Jumanji 与 Waymax

Jumanji 固定版本 `be60de60db789cb708224523ced5271294584a6a`，提交时间 2026-09-04。SearchAndRescue 是连续二维多搜索者任务，动作为旋转与加速，边界周期环绕，默认按首次发现目标给逐智能体奖励。它有局部观测、可替换目标动力学，适合探索/搜索协作；默认环境不是已有 signed-cost 的安全避碰 benchmark。[官方说明](https://instadeepai.github.io/jumanji/environments/search_and_rescue/)、[env.py](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/environments/swarms/search_and_rescue/env.py)。Jumanji 另有 RobotWarehouse、Connector、Level-Based Foraging 等可用于多智能体协作的栅格任务。[环境列表](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/README.md)。

Waymax 固定版本 `a64dfec9be8576b60d9cecc94f406d9812d4a7d0`，提交时间 2025-10-21，是 Waymo 的原生 JAX 多智能体交通行为仿真器。它有多车控制、自行车模型、Overlap/Offroad/Wrong-way 等指标，适合交通安全研究，领域上比粒子导航更复杂；标准使用依赖 Waymo Open Motion Dataset 访问，并有非商业使用协议。[官方 README](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/README.md)、[多智能体教程](https://waymo-research.github.io/waymax/docs/notebooks/multi_actors_demo.html)。

## 单任务补足工作量比较（历史工程参考，选型以上文为准）

当前比较对象是 `DGPPO` 与 `CompositionalLocalDGPPO`，后者继承 `ComposeDGPPO`。两者共用连续 TanhNormal actor、图观测和团队标量奖励；安全量实际形状为 `[agent, cost_channel]`，符号是非正安全、正值违规。我们的方法还检查环境类白名单及 `0 < alpha*dt < 1`。[策略](../../../dgppo/algo/module/policy.py)、[DGPPO](../../../dgppo/algo/dgppo.py)、[补偿实现](../../../dgppo/algo/compositional_local_dgppo.py)、[环境限制](../../../dgppo/algo/compose_dgppo.py)。

| 候选 | 补足工作量判断 | 最小适配与边界 |
| --- | --- | --- |
| 本地 MPEFormation/MPELine/MPETarget/MPESpread/MPECorridor 与四个 LiDAR 任务 | 最少，现有两方法已接受 | 不需要接入新的环境库；变更地图/人数属于配置或场景扩展，仍需相应验证 |
| 外部 JaxMARL SimpleSpread | 低，适合第一个外部适配 | 沿用覆盖奖励并求团队平均；把连续动作从 `[-1,1]` 映射到原生 `[0,1]`；补 agent-agent signed cost；转换原观测、固定时域及安全量时间对齐。原生 landmark 不碰撞，没有独立障碍物 |
| CAMAR（先同构、全向、简单地图） | 中，适合第一个复杂地图避障基准 | 连续动作范围已是 `[-1,1]`；已有逐 agent 奖励、位置/尺寸、碰撞标志。补观测图化、团队聚合和 signed cost。默认观测不区分对象类别，可先评估统一的局部净空通道，而非给策略添加对象身份 |
| JaxNav | 中至较高，取决于安全量与图观测方案 | 已有二维连续动作、逐 agent AgentC/MapC；仍需保留匿名 LiDAR 观测、适配停机/终止。signed 碰撞指示量可以由 bool 构造；若要几何安全裕度，则需补与实际机器人形状一致的距离量 |
| JaxRobotarium Navigation | 较高，不作为省事首选 | 需要处理 controller/barrier、连续动作接口以及缺少邻居观测的问题。此判断针对 Navigation，不泛化为其他七任务均有同样观测 |

SimpleSpread 的原始观测有自身速度、所有目标位置、其他智能体位置，但没有其他智能体速度。它的 global/local reward 可保持原公式后对 agent 取平均。其 landmark 的 `collide=False`，所以它验证的是覆盖与智能体间避碰；给它加静态障碍会构成任务扩展。[SimpleSpread 源码](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple_spread.py)、[连续动作范围](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple.py)。

不能直接把本地 MPE 的 `[x,y,vx,vy,type]` 共享节点和 agent-agent 消息传递照搬到外部任务：即使把边上的相对速度置零，发送节点仍可能泄露自身速度，多层消息还会传播其他 agent 的私有信息。CAMAR 原始观测甚至不含自身速度、邻居身份/类型；JaxNav 的 LiDAR 也不是带身份的邻居状态。可选择按各智能体实际观测构造私有观测子图或观测节点，隔离未授权的信息流；actor 和局部 Vh 都需遵守相同限制。若选择增加可观测状态/通信，则应报告为双方共同使用的修改版环境。[CAMAR get_obs](https://github.com/AIRI-Institute/CAMAR/blob/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58/src/camar/environment.py)、[JaxNav README](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/README.md)、[本地图策略](../../../dgppo/algo/module/policy.py)。

各外部适配共用的基础工作应一次完成：团队 reward 聚合、连续动作仿射映射、保存环境状态/随机 key、观测转图、signed cost、终止与自动重置处理、注册和两方法共享验证。本地 rollout 记录 done 但不会据此重置隐状态，OCP-GAE 也没有 done 参数，不能把外部自动重置产生的跨 episode 转移直接当安全证书演化。还要保持当前状态/下一状态 cost 的时序一致，不能直接把新状态的碰撞 info 当作旧状态的 h。[采样](../../../dgppo/trainer/utils.py)、[GAE](../../../dgppo/algo/utils.py)、[本地 cost 时序](../../../dgppo/env/mpe/base.py)。

时间尺度应使用一次决策转移的实际时长：JaxMARL MPE/JaxNav 默认 `dt=0.1`，当前 `alpha=10` 不满足我们的方法检查；CAMAR 则需使用 `step_dt=dynamic.dt*(frameskip+1)`，不是只读积分器的 `dt`。这些设置应对两方法一致，不能为了通过检查而仅修改一个方法的物理步长。[MPE 默认参数](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/default_params.py)、[JaxNav 源码](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/jaxnav_env.py)、[CAMAR 时间尺度](https://github.com/AIRI-Institute/CAMAR/blob/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58/src/camar/environment.py)。

上述工作量是源码层面的相对判断，未完成实际 wrapper 或运行验证。编队方面，现成且补足最少的是本地 MPEFormation、MPELine、LidarLine；JaxMARL MPE 没有注册同名 Formation/Line，移到其他物理基础上需要额外定义编队目标与奖励，不能作为零场景设计成本的候选。[本地环境注册](../../../dgppo/env/__init__.py)、[JaxMARL MPE 场景列表](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/ReadMe.md)。

## 原先按单任务覆盖面的建议（已由整套选型替代）

1. **保留标准粒子任务语义：JaxMARL MPE。** 适合回答算法能否在团队自定义任务以外奏效。
2. **加入独立的连续导航基准：CAMAR。** 地图、人数和动力学变化明确，且有现成泛化协议。
3. **加入部分观测差速机器人任务：JaxNav。** 可考察不同运动模型及 LiDAR 观测，但保持信息条件公平需要额外设计。
4. **若强调硬件：JaxRobotarium。** 必须明确低层控制器、过滤器和策略各自承担的功能。

这些环境不能直接替换本项目的 `GraphsTuple -> reward/cost` 接口。JaxMARL 使用逐 agent 字典，公共 `step` 还会在 episode 结束时自动重置；接入应检查终止转移、图观测和安全量的语义，而不只映射函数名。[JaxMARL 基类](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/multi_agent_env.py)、[本地接口](../../../dgppo/env/base.py)。Mava 主要提供训练算法和适配，不能当作另一个独立物理任务集。[Mava 官方仓库](https://github.com/instadeepai/Mava)。
