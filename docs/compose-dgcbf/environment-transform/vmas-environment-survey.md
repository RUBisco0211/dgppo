# VMAS 环境调研：DGPPO 与 Compose-DGCBF

调研日期：2026-12-10。本文只做源码与一手资料调研，没有启动训练，也没有测得新的实验结果。

本地依据为当前工作树中的代码，HEAD 为 `c2e649fb52b51685be71e16fe471178ab7d3ba6c`；Compose-DGCBF 指文档中当前使用的 `compositional_local_dgppo`，不把早期 `compose_dgppo` 联合门控变体与它混为同一实验方法。入口及区别见[当前方法说明](../compositional-dgcbf.md)、[算法注册](../../../dgppo/algo/__init__.py)。VMAS 官方源码固定为 [`9658bc56e886f96e4b62033e5df009eccb92122b`](https://github.com/proroklab/VectorizedMultiAgentSimulator/tree/9658bc56e886f96e4b62033e5df009eccb92122b)，避免后续 `main` 变化影响结论。下文“建议”“适合”“成本”均为基于源码的研究判断，不是训练性能结论。

## 1. 结论与推荐顺序

**若选三个环境做两方法主对照，建议 Passage、MultiGiveWay、Transport；若需要最小的让行案例，可用 GiveWay 替换 MultiGiveWay。** 当前仓库已有的 ReverseTransport、Wheel 适合复用 DGPPO 基线，但 Compose-DGCBF 尚不能直接运行，必须先处理其中的共享物体安全通道。JointPassage 很有物理意义，适合作为后续扩展，不宜作为最小接入任务。[本地环境注册](../../../dgppo/env/__init__.py)、[Compose 环境限制](../../../dgppo/algo/compose_dgppo.py)、[官方场景清单](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/README.md)。

| 优先级 | 环境 | 适合回答的实验问题 | 安全约束设计 | 当前接入状态 |
|---|---|---|---|---|
| 第一批 | GiveWay | 狭窄通道中是否能学会让行，减少安全策略停滞 | 每个 agent 对其他 agent、墙的距离 | 两种算法均需新增环境；固定 2 agents |
| 第一批 | Passage | 多机器人拥挤过门时的成功率、安全与通行效率 | 每个 agent 的碰撞、墙/门框间距 | 两种算法均需新增环境；官方固定 5 agents |
| 第一批扩展 | MultiGiveWay | 交汇空间的多人让行与局部安全互补 | 每个 agent 的碰撞、墙距；原墙碰撞罚被注释，需显式补齐 | 两种算法均需新增环境；官方实际固定 4 agents |
| 第二批 | Transport | 合作推重物时的接触协调，以及人数变化 | 可先使用 agent-agent 局部碰撞；机器人与箱的必要接触不能整体判为不安全 | 两种算法均需新增环境；共享箱体安全另行设计 |
| 可选对照 | Navigation | 可变人数的基本避碰与迁移 | agent-agent 距离，必要时边界距离 | 新环境；比现有 MPE/LiDAR 实验增加的物理任务差异较少 |
| 后续扩展 | JointPassage | 刚性连杆/偏置质量造成的强耦合合作过门 | agent、整杆、质量块的几何安全都应覆盖 | 新环境及 joint 物理支持；固定 2 agents；成本高 |

场景事实分别见官方 [GiveWay](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/give_way.py)、[Passage](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/passage.py)、[Transport](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/transport.py)、[Navigation](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/navigation.py)、[JointPassage](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/joint_passage.py)。通道任务提供检验让行/停滞的机会，尚不能推断 Compose 一定优于 DGPPO。

## 2. 当前仓库实际能用什么

### DGPPO 已有两个 VMAS 环境

| 环境 | 本地任务 | `get_cost` 中的逐 agent 通道 | `get_cost` 中的共享通道 |
|---|---|---|---|
| `VMASReverseTransport` | 多机器人从空心箱内部推箱到目标 | 与最近其他机器人的碰撞间距 | **箱中心**与最近障碍物的距离，同一值复制到所有 agent |
| `VMASWheel` | 固定 3 个机器人，推绕中心转动的杆到目标角度 | 与最近其他机器人的碰撞间距 | 杆角度与危险角区的间距，同一值复制到所有 agent |

依据：[ReverseTransport 实现](../../../dgppo/env/vmas/vmas_reverse_transport.py)、[Wheel 实现](../../../dgppo/env/vmas/vmas_wheel.py)。两个环境都返回 `[num_agents, 2]` 的有符号 cost，随后有 margin/截断处理。ReverseTransport 的障碍约束只检查箱中心，不等同于整个箱体不碰障碍；机器人与箱/杆的接触则是任务所需，不能将全部物理接触都算作安全失败。

本地版本与官方同名场景并不完全相同：官方 Wheel 的目标是追踪指定的**绝对角速度**，支持配置人数；本地 Wheel 改为目标角度和危险角区，且断言 `num_agents == 3`。官方 ReverseTransport 没有本地新增的外部障碍安全规范。对外应注明使用 DGPPO 仓库改造版，而不是原生 VMAS benchmark。[官方 Wheel](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/wheel.py)、[官方 ReverseTransport](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/reverse_transport.py)。

这两个环境的机器人动力学只对箱/杆启用接触碰撞过滤；机器人之间仍使用几何距离计算安全 cost。因此“物理碰撞响应”和“被记为不安全的几何重叠”需要区分，不能靠模拟器是否产生接触力判定安全。[ReverseTransport `step` 与 `get_cost`](../../../dgppo/env/vmas/vmas_reverse_transport.py)、[Wheel `step` 与 `get_cost`](../../../dgppo/env/vmas/vmas_wheel.py)。

### Compose-DGCBF 当前不接受这两个环境

`CompositionalLocalDGPPO` 继承 `ComposeDGPPO`；后者按类名检查 `_LOCAL_COST_ENVS`，白名单没有任何 VMAS 环境，因此会抛出 `ValueError`。当前现成的两方法 VMAS 对照环境数量是 **0**；这不代表方法在理论上不能用于 VMAS。[父类检查](../../../dgppo/algo/compose_dgppo.py)、[当前补偿实现](../../../dgppo/algo/compositional_local_dgppo.py)。

仅添加白名单并不足以完成接入：本地补偿是沿 agent 维度、在同一 cost 通道内计算正负残差供需。把同一共享约束复制 N 次，没有获得 N 个不同物理部件的安全裕度。若各 agent 的共享证书完全相同，求和只是乘 N，共享通道不会因此获得新的异号残差补偿机会；若学出的证书不同，也不能仅凭这种差异断言存在真实的物理安全互补。这是根据[补偿公式](../../../dgppo/algo/compositional_local_dgppo.py)和上述 cost 实现得到的分析。

可研究两条路线，但都属于后续设计，而不是当前已有能力：

1. **混合局部/共享通道**：局部碰撞使用 Compose；箱中心或轮角度的共享安全继续独立处理。两方法保持同一安全定义，并明确这扩展了当前算法的通道处理。
2. **真实几何局部分解**：例如把杆分成覆盖整杆的几何部分，定义每个部分的碰撞约束，并证明全部局部安全与原整杆安全一致。简单把共享标量除以 N 或复制 N 份不能代替这项证明。

若仅删除共享约束，得到的是新安全规范下的新 benchmark，不能作为原 ReverseTransport/Wheel 完整安全问题的复现。当前学习型 critic 与 PPO 更新也不能据此声称具有执行时的物理安全保证。[本地方法的保证边界](../compositional-dgcbf.md)。

## 3. 第一批候选的具体选择

### GiveWay：最小的让行机制验证

官方任务是两个机器人在带侧向避让空间的狭窄走廊交换位置，分别到达自己的目标。它适合定义 agent-agent 和 agent-wall 两类真实局部安全量，并检查是否学到一方主动让行。官方人数固定为 2，不适合直接宣称验证了大规模泛化。[官方源码](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/give_way.py)。

尤其要注意：两球半径相同时，双方的 agent-agent 距离约束完全相同，这一通道本身没有异号真实残差可补偿。GiveWay 应主要检验各自 agent-wall 裕度是否产生有效互补，agent-agent 仍需保持安全；若要重点研究多机器人避碰通道的补偿，优先 Passage 或 MultiGiveWay。这个判断来自对称距离公式与本地补偿公式，不是实验结果。

官方 GiveWay 默认有速度控制器，碰撞奖励系数默认全为 0；移植时需要明确动作含义、控制器状态和独立几何安全量。若改用直接力控制，应作为双方共同使用的修改版环境披露。[配置与动作处理](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/give_way.py)。

建议记录双方成功率、无碰撞双方成功率、首次完成时间、超时停滞率、最小安全距离和补偿门控比例。相较于只报告 reward，这些指标能区分有效让行、消极等待和增加碰撞换取通行；它们是本调研建议，尚未实现。

### Passage：多人过门的主候选

官方场景将机器人从障碍隔断一侧送到另一侧的目标区，包含通过开口的协调；源码固定 5 agents。局部安全可以从机器人之间、机器人与可碰撞门框/墙的几何间距构造。保留原有固定人数和地图先做配对对照；若后续改人数，应单独声明为修改版场景并检查初始化、目标及观测维度。[官方源码](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/passage.py)。

### Transport：合作接触与规模扩展

官方支持 `n_agents` 和 `n_packages`，机器人从外侧合作推动重箱到同一目标。它比单纯导航更能展示接触耦合，也可研究人数、箱体质量及箱数变化。原场景没有直接提供本项目需要的独立 signed safety-cost 接口，需另外构造。[官方源码](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/transport.py)。

最小版本可比较同一任务下的 agent-agent 避碰；机器人与箱之间的推力接触应允许。如果增加障碍物和箱体避障，则是新增地图/安全规范，并重新出现共享物体通道的问题。建议先选单箱，明确“完整安全”是否只包含机器人碰撞，再讨论多箱或障碍扩展。

### Navigation：规模对照，避免选错配置

官方支持改变人数、独立目标、碰撞与 LiDAR 配置，适合人数迁移和较低复杂度的环境接入。源码规定 `agents_with_same_goal > 1` 时必须关闭 `collisions`，所以做碰撞安全对照应使用独立目标并开启碰撞；不能把共享目标且关闭碰撞的配置当成标准避碰任务。[官方源码](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/navigation.py)。

## 4. 其他候选及取舍

以下事实均来自固定 commit 的官方源码；第三列是本调研建议。它们目前都未在本项目中注册。

| 场景及源码 | 原任务与人数 | 用于两方法比较的价值与限制 |
|---|---|---|
| [MultiGiveWay](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/multi_give_way.py) | 4 个机器人在障碍交汇空间换位；先读取 `n_agents`，后写死为 4 | 比两人 GiveWay 有更多不同局部风险，值得优先补充；墙碰撞奖励被注释，需另建墙距安全通道；还需移植控制器/摩擦，成本高于最小导航任务 |
| [Flocking](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/flocking.py) | 可配人数的跟随者围绕脚本 target 群行，保持期望间距并避开场景障碍 | 适合动态协同、人数迁移；原碰撞 reward 循环只处理 agent-agent，障碍安全需独立几何 cost；适合作为导航之后的扩展 |
| [Discovery](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/discovery.py) | 默认 5 agents、7 targets，每个 target 默认要 2 agents 靠近才算覆盖；可配人数，目标默认重生 | 合作靠近与机器人分离形成任务/安全张力；接近 target 是任务所需，不能算作避障失败；需保持目标重生随机流 |
| [Sampling](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/sampling.py) | 默认 3 agents、可配；在高斯混合密度网格中采集尚未采过的样本，默认开启碰撞 | 可做探索覆盖与局部避碰；原 reward 只计采样，需单独补安全接口；还要移植网格记忆和随机密度状态，接触任务新意较少 |
| [Balance](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/balance.py) | 可配人数且大于 1，在重力下托起杆和球状负载到目标；杆/球落地失败 | 物理耦合强，但主要安全是共享负载不落地；需额外设计完整物体安全，暂不作为第一批 |
| [BuzzWire](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/buzz_wire.py) | 固定 2 agents，分别以不可碰撞 joint 连接中间球，球或机器人碰路径边界则失败 | 各 agent 墙距可局部定义，但球不碰线仍是共享约束；需 joint 支持，适合共享约束扩展后再做 |
| [Dropout](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/dropout.py) | 可配人数，只要一人到目标，团队另有动作范数能耗罚；`collide=False` | 主要检验角色分工/能耗，原生不适合作为碰撞安全主实验；添加碰撞会改变任务定义 |

若只选三个环境，建议 **Passage + MultiGiveWay + Transport**：前两者检验局部安全与让行，第三个增加合作接触和人数扩展。若重视最小、可解释的机制展示，可用 GiveWay 替换 MultiGiveWay，但应遵守上文双体对称通道的限制。JointPassage 应在完整杆/质量块的安全设计完成后再加入。

## 5. 接入架构与实验口径

**官方 VMAS 是 PyTorch；当前 DGPPO 的 VMAS 环境是 JAX + 本地 Physax。** 本地训练 rollout 使用 `jax.lax.scan`，训练/评估还使用 `jit`、`vmap`；没有通用的 `vmas.make_env` 适配层。[VMAS 官方介绍](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/README.md)、[本地 rollout](../../../dgppo/trainer/utils.py)、[训练器](../../../dgppo/trainer/trainer.py)、[本地 Physax](../../../dgppo/env/vmas/physax/world.py)。

为了复用现有算法与训练设施，优先将选中的场景移植到 JAX/Physax，补上 `MultiAgentEnv` 的 reset、step、图观测、signed cost、渲染与注册。直接使用 PyTorch VMAS 需要另做采样/设备/状态管理适配；不能简单将 tensor 转成 numpy 后放进当前 JIT rollout。[环境接口](../../../dgppo/env/base.py)、[图数据结构](../../../dgppo/utils/graph.py)。成本判断：GiveWay/Passage/Navigation 为相对低至中；Transport 为中；JointPassage/BuzzWire 需 joint 等额外物理支持，成本高。

安全接口建议使用本项目约定：`h <= 0` 安全、`h > 0` 违反。例如 agent-agent 通道可取 `max_j(r_i+r_j+margin-||p_i-p_j||)`；墙通道可取 `margin-min_wall(surface_distance)`。需另外检查安全量是否能从定义的观测恢复，以及不同 agent 的同一通道是否有一致单位、尺度和含义。这些是新增环境设计建议，不是 VMAS 原生已定义的约束。DGPPO 的任务与约束区分见[作者项目页](https://mit-realm.github.io/dgppo/)。

正式实验前还应核验下列本地细节：

- `make_env` 使用 `dt=0.03`，本地 VMAS 的 `World` 默认物理步长为 `0.1`，ReverseTransport/Wheel 又分别执行 4/3 次 frame skip。需说明证书差分中的 dt 是归一化算法时间还是物理时间，并检查 `0 < alpha*dt < 1`；不要在复现实验中静默更改步长。[注册](../../../dgppo/env/__init__.py)、[Physax](../../../dgppo/env/vmas/physax/world.py)、[ReverseTransport](../../../dgppo/env/vmas/vmas_reverse_transport.py)、[Wheel](../../../dgppo/env/vmas/vmas_wheel.py)、[Compose 检查](../../../dgppo/algo/compose_dgppo.py)。
- ReverseTransport 当前将 `n_obs=3` 和 20 维节点特征写死；CLI 的通用 `--obs` 不能被理解为已经支持任意障碍数。[实现](../../../dgppo/env/vmas/vmas_reverse_transport.py)。
- 当前 rollout 固定长度 scan，不能仅返回 `done=True` 就假设官方终止/重置逻辑已被正确移植。成功与失败后的吸收状态、终止处理需要明确；否则 GiveWay/BuzzWire 等场景语义会改变。[rollout](../../../dgppo/trainer/utils.py)。
- 当前两个 VMAS 实现按步前 graph 计算 cost；末状态和 frame-skip 中间状态的几何安全需在评估中明确是否检查，避免漏掉终点/子步碰撞。[ReverseTransport `step`](../../../dgppo/env/vmas/vmas_reverse_transport.py)、[Wheel `step`](../../../dgppo/env/vmas/vmas_wheel.py)。

评估建议同时报告任务成功、无违反任务成功、逐通道违反轨迹比例、最小几何距离、完成时间和停滞率；共享物体安全单独报告，不只混入总体平均。两方法使用相同任务、安全定义、初态集合、训练预算和多个训练 seed；补偿率仅是机制诊断，不能替代物理安全指标。当前项目已有任务收益伴随安全退化的结果，因此无违反任务成功尤其值得保留。[已有实验记录](../experiments.md)。

本次只新增调研文档。后续若接入代码或正式实验，按 [AGENTS.md](../../../AGENTS.md) 从选定 baseline 的干净工作树开始，在 Conda `dgppo` 中完成 train-support 基础设施核验和最小 dry run，再使用 tmux 启动正式实验及独立监控。

## 6. VMAS 是否已有 JAX 移植（2026-12-10 补充）

**有，明确找到的独立社区移植是 [JaxVMAS](https://github.com/jselvaraaj/JaxVMAS)，但它尚未迁移完整 VMAS 场景集。** 本次核实其 `main` 为 `af44071b6b2cb9468c64936869986322d15fb2cf`，最新提交时间为 2025-02-26；PyPI 发布为 `0.0.1a1`，同日发布，属于 alpha 预发布。[代码提交](https://github.com/jselvaraaj/JaxVMAS/commit/af44071b6b2cb9468c64936869986322d15fb2cf)、[PyPI](https://pypi.org/project/jaxvmas/)。它是社区项目，不是 Prorok Lab 官方 VMAS 的 JAX 后端。

### JaxVMAS：物理引擎迁移较广，现成任务很少

本次直接读取完整文件树，确认 `jaxvmas/scenario/` 中只有 `football.py` 和 `mpe/simple.py` 两个任务实现，与 README 列表一致。`scenario_data/road_traffic/` 中虽有地图 XML，但没有对应 road_traffic 场景实现；不能把数据文件当作已移植任务。前文推荐的 Passage、MultiGiveWay、GiveWay、Transport，以及 Wheel、ReverseTransport、JointPassage、Balance、BuzzWire 均不在该版本的场景目录中。[固定版本场景目录](https://github.com/jselvaraaj/JaxVMAS/tree/af44071b6b2cb9468c64936869986322d15fb2cf/jaxvmas/scenario)、[README](https://github.com/jselvaraaj/JaxVMAS/blob/af44071b6b2cb9468c64936869986322d15fb2cf/README.md)。

其可复用内容包括 JAX/Equinox PyTree 状态、批量 World、Sphere/Box/Line 接触和距离计算、射线/LiDAR、速度控制器、多种动力学模型，以及 Joint/JointConstraint 相关代码。`Environment.step` 使用 `eqx.filter_jit`，reset 和 step 都显式返回更新后的环境对象，动作是逐 agent 的 batched array 列表或字典。这不是围绕 PyTorch 环境套一层 JAX wrapper。[World](https://github.com/jselvaraaj/JaxVMAS/blob/af44071b6b2cb9468c64936869986322d15fb2cf/jaxvmas/simulator/core/world.py)、[Joint](https://github.com/jselvaraaj/JaxVMAS/blob/af44071b6b2cb9468c64936869986322d15fb2cf/jaxvmas/simulator/joints.py)、[环境接口](https://github.com/jselvaraaj/JaxVMAS/blob/af44071b6b2cb9468c64936869986322d15fb2cf/jaxvmas/simulator/environment/environment.py)。

但“存在 joint 代码”不等于 JointPassage 已可用，也不证明全部组合关节和碰撞路径已与官方 VMAS 对齐。本次未安装运行，未验证官方轨迹等价、梯度正确性、当前 JAX 依赖兼容性或完整 PPO 训练吞吐。README 自报性能是初步测试，不能直接用于决定 DGPPO 训练预算。[作者性能说明](https://github.com/jselvaraaj/JaxVMAS/blob/af44071b6b2cb9468c64936869986322d15fb2cf/README.md)。

接入本项目仍要补 `GraphsTuple`、任务 reward、独立 signed cost、done/重置和渲染适配，并处理批量方式：JaxVMAS 自带 `num_envs` 维度，本项目环境则通常是单环境接口再由训练器 `vmap`。需要选定哪一层负责 batch，避免多出一层环境维度。另外其 `pyproject.toml` 声明 Python `>=3.11,<4.0`，依赖没有严格固定 JAX/Equinox 版本；本项目 README 推荐 Python 3.10，实际接入前要核验环境兼容性，不应直接升级现有训练环境。[JaxVMAS 打包配置](https://github.com/jselvaraaj/JaxVMAS/blob/af44071b6b2cb9468c64936869986322d15fb2cf/pyproject.toml)、[本地环境接口](../../../dgppo/env/base.py)、[本地 rollout](../../../dgppo/trainer/utils.py)、[项目安装说明](../../../README.md)。

### 本地 Physax：当前项目最直接的 JAX 物理基础

本仓库 `dgppo/env/vmas/physax/` 已是 JAX 实现，包括刚体状态、Sphere/Box/Line、接触力、摩擦、重力、角运动、几何距离及射线相关代码。World 的 `step` 已用 `jax.jit`，并服务于当前 ReverseTransport/Wheel；因此接入其他 VMAS 场景不必从零重写物理引擎。[本地 World](../../../dgppo/env/vmas/physax/world.py)、[形状](../../../dgppo/env/vmas/physax/shapes.py)、[实体状态](../../../dgppo/env/vmas/physax/entity.py)。

它提供的是本项目使用的部分 VMAS 风格 JAX 物理能力，不是全场景移植包；本地目录没有通用 `Joint`/`JointConstraint` 实现。基于代码结构的建议是：Passage、GiveWay、Transport 这类主要需要现有形状和接触的场景，先评估复用本地 Physax；若需要更完整的控制器、传感器或 joint，再评估借鉴 JaxVMAS，而不是立刻整体替换环境后端。

还需区分“列举形状组合”和“实际启用碰撞力”：本地 World 当前启用 Sphere–Sphere、Sphere–Line、Box–Sphere，Line–Line、Box–Line、Box–Box 的力调用被注释。因此多箱 Transport 的箱间碰撞，以及 JointPassage 的杆撞矩形墙，都不是现有引擎已经完整支持的能力；前面的场景成本判断须加上这一物理覆盖核验。[实际碰撞分派](../../../dgppo/env/vmas/physax/world.py:251)。

同名搜索结果需要排除：[eleninisioti/physax](https://github.com/eleninisioti/physax) 在本次核实的版本 `6b9ae2c78fce97eb062ec715afe12775de51ead5` 中，是 Physis 自动机/自复制程序相关项目，不能当作本地二维刚体 Physax 的上游或 JAX VMAS 场景库。[该版本 README](https://github.com/eleninisioti/physax/blob/6b9ae2c78fce97eb062ec715afe12775de51ead5/README.md)。

### DGPPO_MRTransport：可借鉴的专用 JAX 载荷环境

另外找到 [JY-HIM4U/DGPPO_MRTransport](https://github.com/JY-HIM4U/DGPPO_MRTransport)，本次固定提交 `6eab9aebbbba55a125ea0ce661aa4005915fc047`。README 明确说明它派生自 MIT-REALM/dgppo，新增 `vmas_lidar` 合作载荷运输环境和修改的 Physax，包括弹簧耦合、LiDAR 及障碍几何。它与当前项目的环境/图接口更接近，是具体任务的实现参考，但不是官方 VMAS 全场景的 JAX 移植。[派生关系与文件说明](https://github.com/JY-HIM4U/DGPPO_MRTransport/blob/6eab9aebbbba55a125ea0ce661aa4005915fc047/README.md)。

其安全接口也仍有共享负载避障量复制到各 agent 的情况；不能据此绕过 Compose-DGCBF 的局部通道限制。若后续复用，应检查共享通道、active-agent mask、物理步长、动作与奖励定义。[环境 `get_cost`](https://github.com/JY-HIM4U/DGPPO_MRTransport/blob/6eab9aebbbba55a125ea0ce661aa4005915fc047/dgppo/env/vmas_lidar/vmas_collaborative_transport_lidar.py)。

因此本次补充后的工程选择是：**已有 JAX 物理基础可复用，但未找到覆盖前述目标场景、可直接替换进 DGPPO 的完整 JAX VMAS 版本。** JaxVMAS 适合参考物理与接口迁移；本地 Physax 适合继续扩展现有实验；MRTransport 适合研究专用合作载荷任务。以上为源码调研结论，本次没有安装依赖、修改训练代码或启动实验。

## 7. 专门比较 Navigation、Dropout、Dispersion

这三个场景在已核查的 JaxVMAS `af44071b6b2cb9468c64936869986322d15fb2cf` 中**均没有现成实现**。这一结论针对已读版本，不是断言其他地方绝不存在移植。三者都不需要可移动重箱或 joint，基于现有 JAX 物理继续移植的成本，预计低于合作运输/连杆任务；仍须保留官方动力学、状态与奖励语义。[JaxVMAS 场景目录](https://github.com/jselvaraaj/JaxVMAS/tree/af44071b6b2cb9468c64936869986322d15fb2cf/jaxvmas/scenario)。

| 场景 | 官方任务与默认设置 | 对当前两方法的用途 | 建议 |
|---|---|---|---|
| Navigation | 默认 4 人，可配人数；各自到目标，默认 `collisions=True`，使用 LiDAR；可配共享/独立奖励 | 逐 agent 避碰安全量直接，适合最小 JAX 接入及人数迁移对照 | 三者中优先；保持独立目标，必要时明确边界安全 |
| Dropout | 默认 4 人，可配人数；任一机器人到单个目标就完成，团队承受动作范数能耗罚；`collide=False` | 原任务适合研究少数机器人行动与节能分工，缺少直接的避碰约束压力 | 可作为任务协调补充；若用于安全实验，明确新增几何约束、观测及安全初态 |
| Dispersion | 默认 4 人、目标数默认等于人数；所有机器人初始在原点，目标随机；`collide=False`；目标被首次访问后记录 `eaten`，全部被访问才完成 | 研究分工收集、避免重复访问及人数/目标数变化；不是持续覆盖固定目标的任务 | 安全扩展需先修改重叠初态，再定义独立 signed cost，并保留目标消费记忆 |

逐行依据：[Navigation](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/navigation.py)、[Dropout](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/dropout.py)、[Dispersion](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/dispersion.py)。用途及排序是源码分析建议，未训练验证。

### 不能把“物理关闭碰撞”与“不能定义安全”混为一谈

Dropout/Dispersion 即使保留 `collide=False`，仍可另外添加禁止几何重叠的约束，类似一些无接触响应的粒子安全任务；不一定必须打开接触碰撞。但是，新增约束已经改变了原任务的安全规范，应明确命名为安全扩展版，让两个算法共享相同定义。若完全保留原任务且不给有意义的安全 cost，则它们主要比较 PPO 任务学习，而不能有力检验 Compose 的安全残差补偿机制。这是根据当前[补偿计算](../../../dgppo/algo/compositional_local_dgppo.py)作出的实验设计判断。

Dropout 默认 `start_same_point=False`，但源码随机初始化的最小中心距使用 `goal_radius + agent_radius + 0.01 = 0.09`，小于两 agent 半径和 `0.10`，所以默认随机出生也不能保证两圆盘不重叠；开启 `start_same_point=True` 则会全部重叠。[初始化源码](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/dropout.py)。

Dispersion 全员原点出生使任意正最小间距约束在初态就违反；若保留原初态，必须明确研究的是从不安全状态恢复，不能声称从初态开始保持无碰撞。若采用分离初态，则还应检查随机目标是否能在边界附近安全到达。[初始化源码](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/dispersion.py)。另外，在相同初态、相同观测/隐状态、没有身份或其他破缺信号的前提下，共享且置换等变的确定性策略会为所有 agent 输出相同行动；这会妨碍分头收集。分离初态可以同时缓解初始安全与对称性问题，但属于环境修改。这是对[本地共享策略](../../../dgppo/algo/module/policy.py)和[GNN 聚合](../../../dgppo/nn/gnn.py)的条件性分析。

### 不能直接把 JaxNav / SimpleSpread 当成同名场景复现

本次核查 JaxMARL `main` 为 `3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f`。其中 JaxNav 已有 JAX 多机器人导航，但默认差速机器人动作是线速度/角速度，且有地图障碍和不同观测；它是独立导航 benchmark，不是 VMAS Navigation 的移植。若目标仅是现成 JAX 导航安全实验，可以评估它；若目标是复现 VMAS，应保留这一区别。[JaxNav 说明](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/README.md)。

JaxMARL 的 MPE SimpleSpread 和本项目 MPESpread 都是按每步目标到最近机器人的距离计算覆盖奖励；VMAS Dispersion 则记录目标是否已被消费，首次到达才奖励，后续不用继续占据该目标。因此 SimpleSpread/MPESpread 可复用部分图结构与动力学思路，但不能仅改名字当作 Dispersion。[JaxMARL SimpleSpread](https://github.com/bold-lab-ai/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple_spread.py)、[本地 MPESpread](../../../dgppo/env/mpe/mpe_spread.py)、[VMAS Dispersion](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/dispersion.py)。

本项目 reward 接口通常使用团队标量；Dispersion 默认 `share_reward=False`，原生是逐 agent 的首次收集奖励。接入时可明确选择官方已有的 `share_reward=True` 配置，或者定义并披露逐 agent reward 的聚合规则。两方法必须一致，不能在接口适配时静默改变奖励。Navigation 的逐 agent 碰撞奖励也需要同样的聚合约定。[本地 reward 示例](../../../dgppo/env/mpe/mpe_spread.py)、[官方 Dispersion](https://github.com/proroklab/VectorizedMultiAgentSimulator/blob/9658bc56e886f96e4b62033e5df009eccb92122b/vmas/scenarios/dispersion.py)。

若只在这三者中选：**Navigation 做主要安全对照；Dispersion 的安全扩展做分工/覆盖补充；Dropout 做单目标节能分工补充。** 这是按当前研究目标给出的优先级；三个场景均未在本次调研中移植或运行。
