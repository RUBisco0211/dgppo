# JAX 连续动作多智能体安全强化学习 Benchmark 调研与适配分析

核查日期：2026-12-10。本文专门针对“**原生 JAX 实现 + 已有环境安全约束/cost 设定 + 多智能体 + 连续动作空间**”四个条件，调研可经部分适配后在本仓库 `DGPPO` 与 `Compose-DGCBF`（当前方法指 [`compositional_local_dgppo`](../../../dgppo/algo/compositional_local_dgppo.py)，继承 [`ComposeDGPPO`](../../../dgppo/algo/compose_dgppo.py)）上训练和验证的 benchmark。

本地代码基线为当前工作树 HEAD `f4038d5d765517730a021f3b6c291b25b3b524f7`。文中所有外部仓库事实均固定到具体 commit 的官方源码、官方文档与论文一手来源；源码核查事实、适配设计分析与实际运行结果严格分开表述。本次调研仅审查源码与公开资料，未安装新依赖、未修改训练代码，也未启动实验。与通用 JAX MARL 导航库和 VMAS 相关的细节见同目录 [JAX 多智能体 benchmark 调研](jax-multiagent-benchmark-survey.md) 与 [VMAS 环境调研](vmas-environment-survey.md)，本文重点补齐**原生带安全约束/cost 设定**的基准清单、安全语义差异与适配边界。

---

## 1. 核心结论与选型总览

1. **同时满足“原生 JAX + 多智能体 + 连续动作 + 已有独立安全约束/cost”的开源基准目前非常稀缺。** 经典的 CPU/PyTorch 安全多智能体基准（`Safety-Gymnasium`、`Safe-MaMuJoCo`、`Safe-Multi-Agent-Isaac-Gym`、`VMAS`、`MetaDrive`、`GPUDrive`、`PowerGym`/`SustainGym`/`CityLearn`）目前**均没有**公开的原生 JAX 多智能体移植版；最接近 Safety-Gymnasium 的 JAX/MJX 实现 **`CRAX` 严格为单智能体**，而带 JAX 算法后端的 **`MASA-Safe-RL` 其全部多智能体环境均为 CPU 离散/矩阵/表格博弈**。
2. **在原生 JAX 生态中，除本仓库已有的 12 个环境外，真正“已有明确环境安全约束/安全通道、动作连续、可经部分适配接入两方法”的外部候选主要是三类：**
   - **`MIT-REALM/gcbfplus`（5 类动力学，重点 3D `LinearDrone` / `CrazyFlie` 与 2D `DubinsCar`）**：同源 JAX 图环境接口，接入工程量最低；但其 `step()` 原生 `cost` 为标量碰撞率、原生 `reward` 为追踪参考控制器 `u_ref` 的误差，需补逐智能体有符号安全通道并明确任务奖励设定。本质是**动力学与三维扩展**，而非新协作任务类型。
   - **`powerzoojax/PowerZooJax`（`DERs` 12 智能体配电网电压调节任务）**：2026 年原生 JAX 电力系统 CMDP benchmark，原生包含连续 `Box(2)` 动作、共享团队奖励、3 路显式安全 cost（电压/热载/设备）以及 IID/OOD 压力评测集，且时域 `48` 步恰好整除本地 `rnn_step=16`。它是目前唯一跨出“几何避碰”的原生 JAX 合作安全 MARL 基准；核心适配工作在于将全网违例计数转化为公平的逐智能体有符号电压/设备裕度并处理未装机中间母线的全局耦合。
   - **`waymo-research/waymax`（多车连续闭环交通仿真；兼看 `valeoai/v-max` 扩展）**：原生 JAX 多智能体连续控制（`InvertibleBicycleModel` 动作范围已归一化到 `[-1, 1]^2`），原生逐车输出独立安全指标 `OverlapMetric`（0/1）与 `OffroadMetric`（0/1），且源码内部**已自带逐车有符号路沿距离** `compute_signed_distance_to_nearest_road_edge_point`。核心门槛是 WOMD 数据集访问与非商用许可、固定人数子集选取与车-车连续净空补齐。
3. **当前阶段范围约定（用户确认）**：现阶段实验聚焦在**多智能体避障、编队、目标到达及同类平面/三维空间导航与让行环境**，暂不跨出到电力网（`PowerZooJax`）或真实交通数据集（`Waymax`）等异构领域；两者保留为远期跨领域留档。在此范围内，若同时看重“原生 JAX + 已有安全定义 + 适配成本低”，外部优先项依次为 `MIT-REALM/gcbfplus`（3D 无人机/DubinsCar 避障到达）、`CAMAR`（复杂障碍地图避障让行）与 `JaxRobotarium`（无 barrier 连续多机协作，衔接[既有调研](jax-multiagent-benchmark-survey.md)）；若重点检验狭窄通道让行与死锁解除，则可沿本地 `physax` 路线移植 VMAS 的 `GiveWay`/`MultiGiveWay`/`Passage`（见[VMAS 调研](vmas-environment-survey.md)）。
4. **其余原生 JAX 多智能体连续环境（`JaxRobotarium`、`CAMAR`、`JaxMARL/JaxNav`、`Crazyflow`）要么把安全放在低层 CBF 过滤器中、要么仅以奖励碰撞罚或底层物理接触形式存在，均没有现成的独立 CMDP cost 通道**；`MIT-REALM/def-marl` 与本仓库 6 个 MPE 环境完全重合，无净新增任务。

### 候选分级对比总表

| 候选项目（固定 commit） | 原生 JAX 环境 | 连续多智能体 | 已有安全约束形态 | 粒度与符号性 | 与 `DGPPO` / `Compose-DGCBF` 适配度判断 |
| --- | --- | --- | --- | --- | --- |
| [`MIT-REALM/gcbfplus`](https://github.com/MIT-REALM/gcbfplus/tree/fb449907bdbf981aa10f0edfecca02663ddc8037) (`fb44990`) | 是 | 是（5 类动力学，2D/3D） | `safe_mask`/`unsafe_mask`/`collision_mask` + 标量 `cost` | 掩码逐 agent；`get_cost` 为标量均值，需改回逐 agent 有符号几何距 | **适配成本最低**；补齐 3D/非完整动力学，但需明确任务奖励（`u_ref` 追踪 vs 导航） |
| [`powerzoojax/PowerZooJax`](https://github.com/powerzoojax/PowerZooJax/tree/6aed5fd89c07718941538a69068cd5818784332c) (`6aed5fd`) | 是 | 是（`DERs` 12 异构合作；`GenCos` 5 竞争） | 原生独立 CMDP `costs` 向量（电压、热载、设备） | 原生为全网非负计数/聚合；底层 `v_mag` 支持构造逐母线有符号裕度 | **跨领域安全 MARL 首选（仅 `DERs`）**；需局部电压裕度映射、图化与未控母线处理 |
| [`waymo-research/waymax`](https://github.com/waymo-research/waymax/tree/a64dfec9be8576b60d9cecc94f406d9812d4a7d0) (`a64dfec`) | 是 | 是（多车闭环，WOMD） | 原生独立指标 `overlap` / `offroad` / `kinematic_infeasibility` | 逐车 0/1；`roadgraph.py` 内置**逐车有符号路沿距离** | **高逼真交通候选（中高成本）**；受 WOMD 许可与动态有效车数掩码约束 |
| [`valeoai/v-max`](https://github.com/valeoai/v-max/tree/a0c1b8e1a24817c9d741b38f8299957b1b532176) (`a0c1b8e`) | 是（基于 Waymax） | 含 `MultiAgentBraxWrapper`，但新增指标/训练以单车 SDC 为主 | 继承 Waymax + `ttc` / `run_red_light` / `at_fault_collision` 等 | 新增 `ttc`/`run_red_light` 源码绑定单车 `sdc_index` | 可借用其 `ScenarioMax`（nuPlan/nuScenes）与多车 wrapper，安全通道仍须依托 Waymax 逐车指标 |
| [`MIT-REALM/def-marl`](https://github.com/MIT-REALM/def-marl/tree/82330ac25a95376c14bc086cf66cdada599e0c08) (`82330ac`) | 是 | 是（6 个 MPE） | 原生逐 agent 有符号 `cost` | 逐 agent、多通道有符号 | **与本仓库 6 个 MPE 完全重合**，无净新增环境 |
| [`GT-STAR-Lab/JaxRobotarium`](https://github.com/GT-STAR-Lab/JaxRobotarium/tree/6200711f6fb98015579af3e7a534bcfb8bcb69af) (`6200711`) | 是 | 是（连续模式 5~6 协作任务） | 内置 CBF 安全过滤器 `barrier_fn` + 碰撞/越界计数 | 过滤器为联合 QP；原 `info` 计数偏全局复制 | 适合做多协作任务系列（须关 barrier 并补逐机有符号距，详见[既有调研](jax-multiagent-benchmark-survey.md)） |
| [`AIRI-Institute/CAMAR`](https://github.com/AIRI-Institute/CAMAR/tree/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58) (`f39f4c3`) | 是 | 是（全向/差速/混合） | 奖励碰撞罚 + 软接触排斥力 + `is_collision` 状态 | 无独立 cost；默认观测不区分障碍/队友 | 适合作为复杂地图导航泛化系列，安全通道需自建（详见[既有调研](jax-multiagent-benchmark-survey.md)） |
| [`bold-lab-ai/JaxMARL`](https://github.com/bold-lab-ai/JaxMARL/tree/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f) (`3f4f3d3`) | 是 | `JaxNav` / 连续 `MPE` / `MABrax`(已弃用) | 仅奖励碰撞罚或终止（`MABrax` 无安全设定） | 无独立 cost | 均缺少原生 CMDP 安全约束；`MABrax` 已标记 deprecated |
| [`learnsyslab/crazyflow`](https://github.com/learnsyslab/crazyflow/tree/e9d5f32243830e0c4d779fca11ee0e3051765486) (`e9d5f32`) | 是（+ MJX） | 仿真器支持 `n_worlds × n_drones`；内置 Gym 任务偏单机 | MJX 球/盒接触碰撞查询，无现成多机 CMDP cost | 物理接触层 | 适合作为自建 3D 多机高保真任务的底层引擎，非开箱即用 benchmark |
| [`bardhh/cbfkit`](https://github.com/bardhh/cbfkit/tree/29f887fd2d40ce3ca232e9b77428b7ab613588d8) (`29f887f`) | 是 | 少量多机示例 | CBF-CLF-QP 安全过滤器与 MPPI 工具箱 | 控制器/过滤器层 | 控制工具箱而非标准化安全 MARL benchmark 套件 |

---

## 2. 本仓库两方法对环境的硬性契约（适配必检项）

在评估外部安全 benchmark 能否接入本仓库 `DGPPO` 与 `CompositionalLocalDGPPO` 前，必须先对照本地实现确认以下七条硬性约束：

1. **有符号状态级安全值函数 vs 传统非负累积 CMDP（最核心语义鸿沟）**：
   - 多数安全 RL 基准定义的是非负累积代价 $c_t \ge 0$ 与预算约束 $\mathbb{E}[\sum_t c_t] \le d$。
   - 本仓库 `DGPPO` 使用 [`compute_dec_ocp_gae`](../../../dgppo/algo/utils.py#L11-L79) 拟合折扣极大值型安全值函数 $V_h(x_t) \approx \max_{k \ge t} h(x_k)$，要求环境 `get_cost(graph)` 返回形状为 `(num_agents, n_cost)` 的**有符号**代价：$h \le 0$ 表示安全、$h > 0$ 表示违规（本地环境常加 margin `eps=0.5` 并做下界截断，见 [`MPE.get_cost`](../../../dgppo/env/mpe/base.py#L164-L191)）。
   - `CompositionalLocalDGPPO` 进一步依赖同通道内智能体间的正负残差率互补（$d_{i,m} = (v_{i,m}^+ - v_{i,m})/\Delta t + \alpha v_{i,m}$，供给量 $Q_m = \sum_i [-d_{i,m}]_+$，见 [`local_compensation_terms`](../../../dgppo/algo/compositional_local_dgppo.py#L8-L34) 与[方法说明](../compositional-dgcbf.md)）。**因此：**
     - 若外部环境只给出 `{0, 1}` 二值指示量，安全区内 $v_{i,m} = v_{i,m}^+ = 0$，没有随远离危险而增大的负安全裕度，无法提供有物理意义的负残差供给（若强行常值平移 `0 -> -eps`，所有安全点产生相同常数供给，丢失距离几何含义）。
     - 若外部环境只给出全局标量安全代价并复制 $N$ 份，所有智能体看到同一安全量，不构成 N 个真实局部安全裕度的物理互补（同见 [VMAS 调研](vmas-environment-survey.md) 对共享通道的分析）。
2. **共享团队标量奖励**：[`DGPPO.update_inner`](../../../dgppo/algo/dgppo.py#L244-L250) 将 `-rollout.rewards` 作为形状 `(T,)` 的标量团队代价 `T_l` 传给 `Vl` 与 GAE。原生为竞争博弈或纯个体自利奖励的任务（如 `PowerZooJax/GenCos`）不能直接套用而不改变任务博弈性质。
3. **连续同构动作空间 `[-1, 1]^action_dim`**：策略 [`TanhNormal`](../../../dgppo/algo/module/policy.py#L47-L79) 用共享 GNN 对 `node_type=0, n_type=n_agents` 输出 `(-1, 1)^action_dim`。外部动作范围非 `[-1, 1]` 时须在 wrapper 中做仿射映射；若智能体异构，则须确认动作维度一致并把类型编码进节点特征（或扩展分类型输出头，且两方法同步修改）。
4. **图观测与局部信息隔离**：环境必须输出 [`GraphsTuple`](../../../dgppo/env/base.py#L104-L138)。对原环境为部分可观测或匿名观测的任务，不能直接从完整底层 state 把未授权状态（如其他智能体私有状态、未发现目标、全网未观测母线）塞入共享节点或经多跳消息传递泄露。
5. **时间尺度与 `0 < alpha * dt < 1` 约束**：[`ComposeDGPPO.__init__`](../../../dgppo/algo/compose_dgppo.py#L45-L51) 强制校验 `0 < alpha * env.dt < 1`，且默认 `alpha = 10.0`。接入外部环境时，`env.dt` 应反映单次决策步的真实时长（例如 Waymax `dt=0.1` 须同步调低两方法的 `alpha`；PowerZooJax `DERs` 单步为 `0.5 h`，需按统一的时间单位和 `alpha` 校准）。
6. **固定时域、`rnn_step` 整除与禁用自动重置**：[`rollout`](../../../dgppo/trainer/utils.py#L22-L57) 使用固定长度 `jax.lax.scan(..., length=env.max_episode_steps)`，不会按 `done` 清空 RNN 隐状态；`compute_dec_ocp_gae` 也没有 `done` 掩码；[`DGPPO.update`](../../../dgppo/algo/dgppo.py#L166-L172) 要求 `max_episode_steps` 能被 `rnn_step`（默认 `16`）整除且总步数不小于 `batch_size`。因此外部带 `AutoReset` 的环境必须关闭自动重置（或在提前终止时冻结终态），防止跨 episode 转移污染安全值函数。
7. **纯函数 `step(graph, action)` 与白名单**：本地 [`MultiAgentEnv.step`](../../../dgppo/env/base.py#L109-L110) 不接收外部 `PRNGKey`，随机环境须将 `key` 存在 `GraphsTuple.env_states` 中随步推进；[`ComposeDGPPO._LOCAL_COST_ENVS`](../../../dgppo/algo/compose_dgppo.py#L40-L43) 存在显式类名白名单，仅在确认新增环境具备真实局部有符号通道后方可注册。

---

## 3. 重点候选逐项源码核查与适配分析

### 3.1 `MIT-REALM/gcbfplus`（同源 JAX 图安全控制套件：3D 无人机与非完整小车）

- **一手来源**：固定 commit [`fb449907bdbf981aa10f0edfecca02663ddc8037`](https://github.com/MIT-REALM/gcbfplus/tree/fb449907bdbf981aa10f0edfecca02663ddc8037)（2025-06-03），论文 [GCBF+ (IEEE T-RO / arXiv:2401.14554)](https://arxiv.org/abs/2401.14554)。
- **环境与动力学（5 类）**：[`gcbfplus/env/__init__.py`](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/env/__init__.py) 注册了 `SingleIntegrator`（2D）、`DoubleIntegrator`（2D）、`DubinsCar`（2D，状态 `[x, y, theta, v]`，动作 `[omega, acc]`）、`LinearDrone`（3D 线性无人机，6D 状态 + 3D 连续动作）、`CrazyFlie`（3D 非线性四旋翼 + 底层 LQR 追踪，12D 状态 + 4D 世界系速度/偏航角速度连续动作）。详见 [`dubins_car.py`](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/env/dubins_car.py)、[`linear_drone.py`](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/env/linear_drone.py)、[`crazyflie.py`](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/env/crazyflie.py)。
- **接口与动作范围核查**：
  - 与本仓库共享同源 `GraphsTuple`、`StepResult(graph, reward, cost, done, info)`、默认 `dt = 0.03`、`max_step = 256`（整除 `rnn_step=16`）、局部通信图与 LiDAR 障碍射线采样（[`base.py`](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/env/base.py)）。
  - `SingleIntegrator`、`DoubleIntegrator`、`LinearDrone`（3D）、`CrazyFlie`（4D）的 `action_lim()` 均已是 `[-1, 1]`；仅 `DubinsCar` 为 `[-3, 3]`，需线性缩放。
- **已有安全约束实况与适配要点**：
  1. **原 `get_cost` 是标量而非逐智能体有符号张量**：源码中五个环境的 `step()` 均断言 `assert cost.shape == tuple()`，`get_cost()` 返回的是智能体间碰撞率与障碍碰撞率的标量均值（例如 `dubins_car.py` 与 `crazyflie.py`）。同时各环境已实现逐智能体布尔安全/不安全判定 `safe_mask`、`unsafe_mask`、`collision_mask` 及 `inside_obstacles`。适配本仓库两方法时，需将其内部已有几何距离改写为 `(num_agents, 2)` 的逐智能体有符号间距（`agent-agent` 与 `agent-obstacle`/LiDAR 最小净空），并与本仓库 `LidarEnv` 保持一致的 margin 约定。
  2. **原 `reward` 是追踪参考控制器误差**：五个环境的 `step()` 均计算 `reward = -((action - u_ref(graph))**2).mean()`。直接沿用该奖励时，实验测试的是“在无外部 QP 过滤器条件下，RL 策略安全追踪已知参考控制器 `u_ref`”；若希望评测端到端目标到达，须改用与本地 `LidarTarget` 一致的距离+到达+动作惩罚，并在报告中明确声明为任务奖励改动版。
  3. **研究定位边界**：`SingleIntegrator`/`DoubleIntegrator` 与本地 `LidarTarget` 重叠度高；真正有增量价值的是 **3D 多机（`LinearDrone`、`CrazyFlie`）** 和 **2D `DubinsCar`**。按本仓库筛选原则，它们属于动力学与三维空间维度扩展，不能替代多协作任务机制。

---

### 3.2 `powerzoojax/PowerZooJax`（原生 JAX 电力系统 CMDP 套件，重点 `DERs`）

- **一手来源**：固定 commit [`6aed5fd89c07718941538a69068cd5818784332c`](https://github.com/powerzoojax/PowerZooJax/tree/6aed5fd89c07718941538a69068cd5818784332c)（2026-10-22），论文 [arXiv:2609.36052](https://arxiv.org/abs/2609.36052)，公开数据集 [`PowerZooJax/PowerZooDataset`](https://huggingface.co/datasets/PowerZooJax/PowerZooDataset)。
- **5 任务筛选（仅 `DERs` 匹配合作安全 MARL）**：据 [官方 README](https://github.com/powerzoojax/PowerZooJax/blob/6aed5fd89c07718941538a69068cd5818784332c/README.md)，全套包含 5 个原生 JAX CMDP 任务：
  - **`DERs`（推荐主候选）**：`case141`（141 节点放射状配电网），**12 个异构协作智能体**（4 储能电池 + 4 光伏逆变器 + 4 柔性负荷，分别部署在固定母线 `[9, 55, 17, 122]`、`[6, 73, 72, 82]`、`[41, 70, 135, 24]`），每智能体 `Box(2)` 连续动作（均经统一 `[-1, 1]` 映射，内部按资源类型做物理截断），`15-D` 局部 K-hop 邻域观测，共享团队奖励 $r_t = -w_{\mathrm{loss}} P_{\mathrm{loss},t}^{\mathrm{MW}}$，时域 `48` 步 × `30 min` = `24 h`（见 [`benchmarks/ders/configs/task.yaml`](https://github.com/powerzoojax/PowerZooJax/blob/6aed5fd89c07718941538a69068cd5818784332c/benchmarks/ders/configs/task.yaml) 与 [`docs/en/benchmarks/ders.md`](https://github.com/powerzoojax/PowerZooJax/blob/6aed5fd89c07718941538a69068cd5818784332c/docs/en/benchmarks/ders.md)）。
  - **`GenCos`（不建议直接接入合作方法）**：`case5` 5 个发电商竞争竞价，`Box(3)` 连续动作，但官方明确定义为部分可观测**竞争马尔可夫博弈**（逐发电商利润奖励 $\Pi_{i,t}$），热载过载仅作为市场侧诊断通道（[`docs/en/benchmarks/gencos.md`](https://github.com/powerzoojax/PowerZooJax/blob/6aed5fd89c07718941538a69068cd5818784332c/docs/en/benchmarks/gencos.md)），不符合本仓库共享团队奖励合作设定。
  - **`TSO` / `DSO` / `DCMG`（单智能体集中控制）**：均为单智能体 CMDP（其中 `TSO` 含混合连续-离散开关动作），不直接属于多智能体任务。
- **已有安全约束实况（源码级核查）**：
  - 底层 [`DistGridEnv`](https://github.com/powerzoojax/PowerZooJax/blob/6aed5fd89c07718941538a69068cd5818784332c/powerzoojax/envs/grid/dist.py)（文档见 [`docs/en/physics/distribution.md`](https://github.com/powerzoojax/PowerZooJax/blob/6aed5fd89c07718941538a69068cd5818784332c/docs/en/physics/distribution.md) 与 [`docs/en/api/distribution.md`](https://github.com/powerzoojax/PowerZooJax/blob/6aed5fd89c07718941538a69068cd5818784332c/docs/en/api/distribution.md)）在计算图内完成放射状潮流求解（BFS）并显式输出三路独立 CMDP 安全向量：
    - `cost_voltage_violation`：全网电压超出 `[0.94, 1.06]` p.u. 的母线**数量**；
    - `cost_thermal_overload`：全网视在功率 $|S| > \text{line\_cap}$ 的支路**数量**；
    - `cost_resource`：各挂载资源包上报的设备约束违例之和。
  - 官方在 `DERs` 正式评测路径中采用真实 Ausgrid 负荷 + GB 光伏数据，并提供 5 个评测 split（`train`、`iid`、`voltage_tightening`、`pv_penetration_shift`、`load_stress`）、`voltage_violation_rate <= 0.0` 安全门限及 `no_control`/`volt_droop` 非学习基线；其官方默认训练路径使用固定罚权重的 `ippo`/`ippo_safe`，同时保留了 `ippo_lagrangian` 作为 CMDP 对照。
- **适配 `DGPPO` 与 `Compose-DGCBF` 的关键设计点**：
  1. **安全通道的逐智能体有符号化（最关键）**：原生三路 cost 属于**全局非负计数**，不能直接复制 12 份当作局部安全通道。所幸底层 `DistGridState` 已直接保存全网逐母线电压幅值 `v_mag`、逐支路潮流 `(p_branch, q_branch)` 与各资源状态 `resource_states`。适配时可构造两类方案并在两方法间保持一致：
     - **局部有符号电压裕度**：对每个智能体 $i$ 负责的局部母线集合 $\mathcal{B}_i$（例如按馈线电气距离将 141 个母线划分为 12 个互斥或覆盖分区，或先取各智能体自身及 K-hop 邻域母线），定义有符号电压安全量 $h_i^{\mathrm{volt}} = \max_{b \in \mathcal{B}_i}\max(v_b - v_{\max},\, v_{\min} - v_b)$（带内严格为负、越限为正）。这种分解既物理真实，又天然契合 `Compose-DGCBF`：馈线末端某节点电压逼近上限时，上游/邻近储能或光伏节点具有富余负裕度，可通过无功/有功协调实现跨智能体安全互补。
     - **设备约束与未控支路热载**：各资源自身的可行域/荷电状态边界可写成逐智能体有符号通道；若保留全网热载通道，须明确按支路归属分区或采用“局部+全局混合安全通道”扩展（评测时仍原样汇报官方 `voltage_violation_rate`、`cost_thermal_overload`、`mean_p_loss_mw`，保证与原 benchmark 指标对齐）。
  2. **图结构与异构策略**：12 个智能体动作维度相同（均为 2D）、局部观测维度相同（均为 15D）。可按馈线拓扑（`BFSTopoData`）的 K-hop 邻接关系构建稀疏通信图，并在节点特征上拼接 3 维资源类型 one-hot（Battery/PV/FlexLoad），使本仓库共享 GNN actor/Vh 直接可运行；后续也可对照增加分类型输出头（typed head）做消融。节点输入须严格限定在原生 15D 局部观测内，避免泄露全网 141 节点状态。
  3. **时域与时间步长**：`max_steps = 48` 恰好被本地默认 `rnn_step = 16` 整除（3 个 chunk）；`dt_hours = 0.5` 若直接作为 `env.dt` 传入，默认 `alpha = 10` 会触发 `0 < alpha * dt < 1` 报错，需在两方法间统一采用归一化步长或调低 `alpha`（如 `dt=0.5` 配合 `alpha < 2.0`，或将单步抽象为固定 `dt` 并在实验配置中明示）。同时须关闭外层自动重置并把 `PRNGKey` 收入 `env_states`。

---

### 3.3 `waymo-research/waymax` 与 `valeoai/v-max`（原生 JAX 多车连续闭环自动驾驶）

- **一手来源**：
  - Waymax 固定 commit [`a64dfec9be8576b60d9cecc94f406d9812d4a7d0`](https://github.com/waymo-research/waymax/tree/a64dfec9be8576b60d9cecc94f406d9812d4a7d0)（2025-10-23），论文 [NeurIPS 2023 / arXiv:2310.08710](https://arxiv.org/abs/2310.08710)。
  - V-Max 固定 commit [`a0c1b8e1a24817c9d741b38f8299957b1b532176`](https://github.com/valeoai/v-max/tree/a0c1b8e1a24817c9d741b38f8299957b1b532176)（2026-10-12），论文 [arXiv:2503.08388](https://arxiv.org/abs/2503.08388)。
- **环境与动力学实况**：
  - [`BaseEnvironment`](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/env/base_environment.py) 原生支持多车闭环控制（`max_num_objects` 如 128），[`InvertibleBicycleModel`](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/dynamics/bicycle_model.py) 直接以 **`[-1.0, 1.0]^2`** 作为加速度与曲率转向的归一化连续动作接口，步长 `dt = 0.1 s`（10 Hz），标准 WOMD 场景含 10 步历史 + **80 步闭环仿真**（`80` 恰好被 `rnn_step=16` 整除）。
  - **安全约束源码实况**：
    - [`OverlapMetric`](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/metrics/overlap.py)：通过 `geometry.compute_pairwise_overlaps` 计算逐对象 `(..., num_objects)` 的 2D 定向包围盒重叠指示（0/1）。
    - [`OffroadMetric`](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/metrics/roadgraph.py)：对外返回逐对象 0/1 指标，但底层函数 `compute_signed_distance_to_nearest_road_edge_point` **原生计算车辆四角点到最近路沿/中线点的有符号距离**（路内为负、越界为正，`is_offroad` 仅是对该有符号距离取 `any(distances > 0)`），可直接取四角点最大值作为逐车有符号路沿安全通道 `h_offroad`！
    - 注意 [`WrongWayMetric`](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/metrics/roadgraph.py) 源码通过 `select_by_onehot(..., is_sdc)` 仅对单车 SDC 计算，不属于全员多智能体指标。
  - **`V-Max` 补充核查**：V-Max 提供了 `ScenarioMax`（把 nuPlan、nuScenes 与 WOMD 统一到 Waymax 格式）以及 [`MultiAgentBraxWrapper`](https://github.com/valeoai/v-max/blob/a0c1b8e1a24817c9d741b38f8299957b1b532176/vmax/simulator/wrappers/interfaces/multi_agent.py)（默认以 `("offroad", "overlap", "run_red_light")` 判终止）；但源码核查确认其新增安全指标（如 [`TimeToCollisionMetric`](https://github.com/valeoai/v-max/blob/a0c1b8e1a24817c9d741b38f8299957b1b532176/vmax/simulator/metrics/ttc.py) 与 `get_id_red_for_sdc`）同样硬编码为单个 `sdc_index`。因此多车安全接入应以 Waymax 逐车内核为主，仅按需复用 V-Max 的多数据集加载能力。
- **适配 `DGPPO` 与 `Compose-DGCBF` 的主要门槛**：
  1. **动态有效车数**：真实交通场景中不同时刻的 `valid` 车辆数变化，而本仓库 `DGPPO` 与 GNN 假定固定 `num_agents` 全员有效。需筛选固定 `K` 辆交互车辆子集由策略共同控制（其余背景车用日志回放或 IDM 驱动），并在场景采样时保证该 `K` 辆车在 80 步内全程有效。
  2. **车-车连续安全裕度与团队奖励**：路沿通道可直接复用 `compute_signed_distance_to_nearest_road_edge_point`；车-车碰撞通道需在 `OverlapMetric` 之外补充有符号距离（如多圆盘近似或 OBB 有符号分离距），并定义双方法共用的团队进度/舒适/合规奖励（原生 Waymax `LinearCombinationReward` 可按需组合或剥离安全惩罚避免与 `Vh` 混叠）。
  3. **时间尺度与许可**：`dt = 0.1 s` 须同步调低两方法的 `alpha`（满足 `0 < alpha * 0.1 < 1`）；须遵守 Waymax 非商用许可及 WOMD/nuPlan 数据集注册条款。

---

### 3.4 与其余原生 JAX 候选的关系（`Def-MARL`、`JaxRobotarium`、`CAMAR`、`JaxNav`、`Crazyflow`）

- **`MIT-REALM/def-marl`**（[`82330ac`](https://github.com/MIT-REALM/def-marl/blob/82330ac25a95376c14bc086cf66cdada599e0c08/defmarl/env/__init__.py)）：仅注册 `MPETarget`、`MPESpread`、`MPELine`、`MPEFormation`、`MPECorridor`、`MPEConnectSpread` 六个任务，与本仓库 `dgppo/env/mpe` 源码一致（详见[来源核查](mpe-environment-provenance.md)），不产生新 benchmark。
- **`GT-STAR-Lab/JaxRobotarium`**（[`6200711`](https://github.com/GT-STAR-Lab/JaxRobotarium/tree/6200711f6fb98015579af3e7a534bcfb8bcb69af)）：其原生安全设定是底层的 **CBF-QP 安全过滤器**（`controller.barrier_fn`）加碰撞/越界计数，不是策略训练用的独立有符号 cost。若用于比较 `DGPPO` 与 `Compose-DGCBF` 的裸策略安全性，必须关闭 `barrier_fn` 并按[既有调研](jax-multiagent-benchmark-survey.md)为 5~6 个协作任务统一补齐逐机碰撞/边界有符号 cost。
- **`AIRI-Institute/CAMAR`**（[`f39f4c3`](https://github.com/AIRI-Institute/CAMAR/tree/f39f4c352f4036f6bb96a504ca6c0219b5f5ab58)）与 **`bold-lab-ai/JaxMARL`（`JaxNav` / 连续 `MPE`）**（[`3f4f3d3`](https://github.com/bold-lab-ai/JaxMARL/tree/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f)）：仅有奖励碰撞罚或软排斥接触力，无独立 CMDP 安全通道；且 `JaxMARL/MABrax` 官方已标记 deprecated、无安全约束（详见[既有调研](jax-multiagent-benchmark-survey.md)）。
- **`learnsyslab/crazyflow`**（[`e9d5f32`](https://github.com/learnsyslab/crazyflow/tree/e9d5f32243830e0c4d779fca11ee0e3051765486)，论文 [arXiv:2606.01478](https://arxiv.org/abs/2606.01478)）：高精度原生 JAX + MJX 四旋翼仿真器，底层支持 `n_worlds × n_drones` 并行与 MJX 球/盒碰撞查询，但官方内置 Gymnasium 任务偏单机轨迹控制，未附带现成多机安全 MARL CMDP benchmark 套件，适合作为后续自建 3D 多机高保真环境的物理底座。
- **`bardhh/cbfkit`**（[`29f887f`](https://github.com/bardhh/cbfkit/tree/29f887fd2d40ce3ca232e9b77428b7ab613588d8)，论文 [arXiv:2404.07158](https://arxiv.org/abs/2404.07158)）：原生 JAX 的 CBF-CLF-QP 安全过滤器与 MPPI 控制工具箱，仅有少量多机示例，不属于标准化 Safe MARL 基准。

---

## 4. 明确排除与易混淆项核查清单（防误选）

以下知名安全 RL / MARL 项目在检索中常与 JAX、安全约束或多智能体共同出现，但经一手源码核查确认**不满足本次全部条件**：

| 项目 | 一手来源（固定 commit 或官方仓库） | 核查实况与排除原因 |
| --- | --- | --- |
| **CRAX** | [`TTomilin/CRAX`](https://github.com/TTomilin/CRAX/tree/63504b540705be98024abd675e646ff5e046c6c2) (`63504b5`) / [arXiv:2606.20376](https://arxiv.org/abs/2606.20376) | 原生 JAX（Brax + MJX）、连续动作、显式独立 CMDP `cost`（类似 Safety-Gymnasium 的 Goal/Circle/Button/Push/Velocity/Lift/Height/Pathway/Reacher），但**严格为单智能体**，无多智能体任务。 |
| **MASA-Safe-RL** | [`sacktock/MASA-Safe-RL`](https://github.com/sacktock/MASA-Safe-RL/tree/18b5636bdbbd7705bc545dd61ce5a25f0b726930) (`18b5636`) / [`masa/envs/__init__.py`](https://github.com/sacktock/MASA-Safe-RL/blob/18b5636bdbbd7705bc545dd61ce5a25f0b726930/masa/envs/__init__.py) | 仅部分学习算法使用 JAX/Flax；**全部 35 个环境基于 CPU Gymnasium/PettingZoo**，且注册在 `MARL_ENV_REGISTRY` 中的多智能体环境全部为**离散矩阵/表格博弈**（Bertrand/Chicken/Congestion/DPGG/Inspection/CaptureTheFlag/CleanUp/MarkovStagHunt），无连续多智能体环境。 |
| **cbf-rl-environment** | [`hishambhatti/cbf-rl-environment`](https://github.com/hishambhatti/cbf-rl-environment/tree/ab74116a933d29f4e90ed00a5e883847d16da219) (`ab74116`) | 多智能体双积分器 + CBF 消融环境，但官方 README 明确要求 **PyTorch + CUDA + `qpth`**，并非 JAX 实现。 |
| **Safety-Gymnasium** | [`PKU-Alignment/safety-gymnasium`](https://github.com/PKU-Alignment/safety-gymnasium) / [arXiv:2310.12567](https://arxiv.org/abs/2310.12567) | 包含连续多智能体安全任务（如 `SafetyAntMultiGoal`），但底层为 **CPU MuJoCo / Isaac Gym + PyTorch**，无原生 JAX/MJX 移植版。 |
| **Safe-MaMuJoCo** / **Safe-MA-Isaac-Gym** | [`chauncygu/Safe-Multi-Agent-Mujoco`](https://github.com/chauncygu/Safe-Multi-Agent-Mujoco) / [`Safe-Multi-Agent-Isaac-Gym`](https://github.com/chauncygu/Safe-Multi-Agent-Isaac-Gym) | 经典连续多智能体安全基准，但分别基于 **CPU MuJoCo + PyTorch** 与 **Isaac Gym + PyTorch**，尚无公开 JAX/MJX 版本。 |
| **Safe-Control-Gym** / **GUARD** | [`utiasDSL/safe-control-gym`](https://github.com/utiasDSL/safe-control-gym) / [`intelligent-control-lab/guard`](https://github.com/intelligent-control-lab/guard) | 均为 **非 JAX（PyBullet/CPU MuJoCo）且单智能体**。 |
| **GPUDrive** / **MetaDrive** | [`Emerge-Lab/gpudrive`](https://github.com/Emerge-Lab/gpudrive) / [`metadriverse/metadrive`](https://github.com/metadriverse/metadrive) | GPUDrive 内核为 C++/CUDA Madrona（非原生 JAX 计算图），MetaDrive 为 Panda3D/Bullet CPU。 |
| **VMAS（官方原版）** | [`proroklab/VectorizedMultiAgentSimulator`](https://github.com/proroklab/VectorizedMultiAgentSimulator) | **PyTorch** 后端；本仓库仅含其 2 个 JAX `physax` 改造场景，详见 [VMAS 调研](vmas-environment-survey.md)。 |
| **PowerGym** / **SustainGym** / **CityLearn** / **RL2Grid** | [`sustaingym`](https://github.com/chrisyeh96/sustaingym) / [`CityLearn`](https://github.com/intelligent-environments-lab/CityLearn) / [`RL2Grid`](https://github.com/emarche/RL2Grid) | 均为 CPU（OpenDSS/Grid2Op/NumPy）电力与能源安全基准；原生 JAX 对应物即为上文 `PowerZooJax`。 |
| **MuJoCo Playground** / **Brax** / **Jumanji** | [`google-deepmind/mujoco_playground`](https://github.com/google-deepmind/mujoco_playground) / [`google/brax`](https://github.com/google/brax) / [`instadeepai/jumanji`](https://github.com/instadeepai/jumanji) | 前两者以单智能体物理控制为主且无安全 MARL 套件（MuJoCo Playground 新版已转向 PyTorch/Warp）；Jumanji 连续任务缺少多智能体安全约束设定。 |
| **SafeDiSTL**（2026 论文） | [arXiv:2610.13737](https://arxiv.org/abs/2610.13737) | 涉及连续多智能体 STL 安全约束分解，但未查到公开可核查的 JAX 代码仓库。 |

---

## 5. 针对本仓库的推荐接入顺序与工程评估

结合当前阶段**不跳脱出多智能体避障、编队、目标到达及空间导航/让行环境**的范围决定，以及“优先检验 `DGPPO` 与 `CompositionalLocalDGPPO` 差异、共用统一安全定义与评测协议”的目标，建议按如下顺序推进：

### 当前阶段优先候选（避障 / 编队 / 目标到达 / 空间让行）

| 优先顺序 | 目标基准 | 核心实验增量 | 主要适配工作量 | 风险与注意事项 |
| --- | --- | --- | --- | --- |
| **1（最低门槛 / 3D 与非完整避障到达）** | `MIT-REALM/gcbfplus`（`CrazyFlie`、`LinearDrone`、`DubinsCar`） | 在避障 + 目标到达范式内，从 2D 粒子扩展到 **3D 无人机**与非完整小车 | **低**：同源 `GraphsTuple` 与 `dt=0.03`；将标量 `get_cost` 改为 `(N, 2)` 逐机有符号间距；`DubinsCar` 做 `[-3,3]` 动作映射；明确奖励沿用 `u_ref` 追踪或改目标导航 | 主要是动力学与空间维度变化，不应宣称为新增多类协作任务；若改奖励须对两方法保持一致并明确披露 |
| **2（复杂静态障碍与让行泛化）** | `AIRI-Institute/CAMAR`（全向 / 差速，迷宫与 MovingAI 地图） | 面向**复杂障碍布局、狭窄通道让行、地图与人数泛化**的独立外部目标到达基准（带 Easy/Medium/Hard 协议） | **中**：动作范围已是 `[-1,1]`；需将局部对象向量观测转为图（保持不泄露对象身份或明确声明扩展）、补逐机有符号净空 cost、统一团队奖励与 `step_dt` 下的 `alpha` | 原生无独立 signed cost，补安全通道应披露为安全扩展；注意其软碰撞排斥力与本地无接触力 MPE 的物理差异（详见[既有调研](jax-multiagent-benchmark-survey.md)） |
| **3（多任务平面避碰协作套件）** | `JaxRobotarium` 连续无 barrier 子集（5~6 任务） | 在同一平面多机避碰与边界安全框架下，扩展发现、采集、搬运、追捕等协作目标 | **中**：共用底层适配一次覆盖多任务，关闭 `barrier_fn` 并补逐机有符号碰撞/边界 cost（详见[既有调研](jax-multiagent-benchmark-survey.md)） | 原生安全是 CBF 过滤器而非 CMDP cost，须明确标注为无 barrier 连续安全扩展子集 |
| **4（针对死锁/让行的本地 `physax` 扩展）** | VMAS `GiveWay` / `MultiGiveWay` / `Passage`（向本地 JAX `physax` 移植） | 直接针对**狭窄走廊/过门拥挤让行**检验 Compose-DGCBF 能否缓解局部保守与停滞 | **中至高**：需将 PyTorch 场景移植到本地 `physax` 并补齐墙体/门框逐机有符号间距（详见[VMAS 调研](vmas-environment-survey.md)） | 属于基于现有 `physax` 的自移植扩展，不是即插即用的外部 JAX 包 |

> 注：编队任务（圆周编队、直线编队）目前外部原生 JAX 连续安全库中并无现成注册实现，建议继续沿用本地已有的 `MPEFormation`、`MPELine`、`LidarLine`，无需为编队重复造外部轮子。

### 跨领域远期留档（当前阶段暂不接入）

- **`PowerZooJax`（`DERs` 12 智能体配电网）**：原生 JAX 连续 CMDP、共享团队奖励与显式 3 路安全 cost，且 `48` 步整除 `rnn_step=16`；若后续需要将方法推广至非几何避碰的网络化信息物理系统（CPS），可优先启用。
- **`Waymax`（多车闭环交通，兼看 `V-Max`）**：原生 JAX 多车连续控制与逐车有符号路沿距离；若后续进入自动驾驶闭环场景并完成 WOMD/nuPlan 数据许可准备，可再纳入。

以上排序与工作量均为基于固定 commit 源码核查的工程判断，不代表已在本机完成依赖安装、接口接入或训练验证。
