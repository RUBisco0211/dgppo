# DGPPO 的 MPE 环境来源

核查日期：2026-12-10。核查范围为 OpenAI MPE、MIT-REALM 的 DGPPO / Def-MARL / GCBF+ / GCBF-PyTorch，以及 InforMARL、marl_transfer 的公开代码和论文。本次只读源码及 git 历史，没有修改训练代码或运行实验。文档区分任务概念来源、源码共享、公开提交顺序；它们不能互相替代。

## 结论

**这是一套在作者团队 JAX 图环境框架中实现和改造的 MPE 风格安全任务，不能称为全部任务均由作者首创，也不能称为原版 OpenAI MPE 的直接调用。** 同团队 Def-MARL 包含同名六任务，其论文附录给出了比 DGPPO README 更明确的任务来源。[DGPPO 六任务](https://github.com/MIT-REALM/dgppo/tree/9011f494f4e5af215935c8877ea77ab8d9abeb83/dgppo/env/mpe)、[Def-MARL 六任务](https://github.com/MIT-REALM/def-marl/tree/82330ac25a95376c14bc086cf66cdada599e0c08/defmarl/env)、[Def-MARL 论文附录 E-B1](https://arxiv.org/html/2504.15425v1)。

## 任务设计来源

| 任务 | 可以核实的前人工作 / 归因 | 证据边界 |
| --- | --- | --- |
| Target | Def-MARL 附录 E-B1 在任务名后引用 Nayak 等的 InforMARL（ICML 2023，[51]）；InforMARL 有各自指定目标、随机障碍的导航任务 | 支持沿用既有任务概念，不能直接证明逐行移植 |
| Spread | OpenAI `simple_spread` 已有集体覆盖目标；InforMARL 称类似任务为 Coverage | DGPPO 改了动力学、奖励、障碍、安全 cost，不能视作等价 benchmark |
| Formation | Def-MARL 附录明确引用 Agarwal 等的 Learning Transferable Cooperative Behavior in Multi-Agent Teams（AAMAS 2020，[2]）；其公开仓库有 `simple_formation.py` | 圆周编队的概念已有；DGPPO 的目标生成及匹配方式有变化 |
| Line | 同上，[2]；其仓库有 `simple_line.py` | 直线编队的概念已有；DGPPO 对少量智能体的端点处理不同 |
| Corridor | Def-MARL 附录列出这项任务，但任务名后未列外部来源 | 确认属于团队的改造任务集；未查到直接父本不等于证明概念首创 |
| ConnectSpread | 同上，附录定义了额外的邻近/连通约束 | 同样不能凭未列来源断言概念首创 |

任务引用与名称直接见 [Def-MARL 附录 E-B1 及 References](https://arxiv.org/html/2504.15425v1)。该文还说明在前四类任务中加入三个静态障碍以增加难度。注意其 v1 中 Spread 后的 [17] 对应 Dames、Tokekar、Kumar 2017 的目标检测/定位/跟踪论文；该引文不是某个 MPE 场景源码链接，因此这里不据此推断源码继承。

独立可核查的早期实现和任务说明：

- [OpenAI simple_spread](https://github.com/openai/multiagent-particle-envs/blob/master/multiagent/scenarios/simple_spread.py)：对每个 landmark 计算最近智能体距离。
- [InforMARL 项目页](https://nsidn98.github.io/InforMARL/)：明确列出 Target、Coverage、Formation、Line 四任务；[ICML 2023 正式出版页](https://proceedings.mlr.press/v202/nayak23a.html)列出的作者与 DGPPO 作者不同，不能因都在 MIT 就认为是同一团队原创。
- [InforMARL navigation_graph.py](https://github.com/nsidn98/InforMARL/blob/7d3c42a66006991ec2c3462e065f0449317d5470/multiagent/custom_scenarios/navigation_graph.py)：各智能体到自己的目标、随机障碍；直接导入原版 `World/Agent/Landmark`。[README](https://github.com/nsidn98/InforMARL/blob/7d3c42a66006991ec2c3462e065f0449317d5470/README.md)解释了对 OpenAI MPE 的修改。
- [marl_transfer README](https://github.com/sumitsk/marl_transfer/blob/50021418100b08545b9942daed63eec722bfc78e/README.md)：提供 Spread、Formation、Line；说明该工作发表于 ICML 2019 workshop，Def-MARL 则引用其 AAMAS 2020 版本。
- [marl_transfer Formation](https://github.com/sumitsk/marl_transfer/blob/50021418100b08545b9942daed63eec722bfc78e/mape/multiagent/scenarios/simple_formation.py)、[Line](https://github.com/sumitsk/marl_transfer/blob/50021418100b08545b9942daed63eec722bfc78e/mape/multiagent/scenarios/simple_line.py)：GitHub 连接器返回两文件最后修改时间为 2019-06-03。

旧 Formation 使用当前智能体最小极角确定圆周旋转方向，并通过 `linear_sum_assignment` 做一对一匹配。DGPPO 使用固定 `linspace(0, 2π, N)`，每个虚拟目标独立找最近智能体。旧 Line 目标含两个端点；DGPPO 在 N≤3 时取内部点、N>3 时含端点。这些差异支持“任务沿用但实现改造”，不支持“原封移植”。对照 [DGPPO Formation](https://github.com/MIT-REALM/dgppo/blob/9011f494f4e5af215935c8877ea77ab8d9abeb83/dgppo/env/mpe/mpe_formation.py)、[DGPPO Line](https://github.com/MIT-REALM/dgppo/blob/9011f494f4e5af215935c8877ea77ab8d9abeb83/dgppo/env/mpe/mpe_line.py)。

## 作者其他仓库中的工程延续

### GCBF-PyTorch / GCBF+

GCBF-PyTorch 的环境为 SimpleCar、SimpleDrone、DubinsCar，没有这六个 MPE 类。[固定版本 README](https://github.com/MIT-REALM/gcbf-pytorch/blob/0daa6731d74f1d2c8859189d7f68070262711f5c/README.md)、[环境目录](https://github.com/MIT-REALM/gcbf-pytorch/tree/0daa6731d74f1d2c8859189d7f68070262711f5c/gcbf/env)。

GCBF+ 则有 SingleIntegrator、DoubleIntegrator、DubinsCar、LinearDrone、CrazyFlie，也没有六个 MPE 类。但其图数据和初始化工具与 DGPPO 共享大量实现。[固定版本 README](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/README.md)、[环境目录](https://github.com/MIT-REALM/gcbfplus/tree/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/env)。

直接文件对比：

- GCBF+ `utils/graph.py` 与 DGPPO `9011f49` 的对应文件，除 DGPPO 增加三行 `__getnewargs__` 和末尾空行外相同，包括 `EdgeBlock`、`GraphsTuple`、`GetGraph.to_padded`。连接器报告 GCBF+ 该文件最后修改时间为 2024-01-26。[GCBF+ graph.py](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/utils/graph.py)、[DGPPO graph.py](https://github.com/MIT-REALM/dgppo/blob/9011f494f4e5af215935c8877ea77ab8d9abeb83/dgppo/utils/graph.py)。
- `env/utils.py` 的目标/初态拒绝采样主体也大量一致，DGPPO 增加无障碍处理和长方形采样范围等。[GCBF+ 工具](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/env/utils.py)、[DGPPO 工具](https://github.com/MIT-REALM/dgppo/blob/9011f494f4e5af215935c8877ea77ab8d9abeb83/dgppo/env/utils.py)。
- GCBF+ DoubleIntegrator 的 `m=0.1`、`dt=0.03` 与 Euler 分支中的 `action/m`，和 DGPPO MPE 的 `action*10`、`dt=0.03` 形式一致，但 GCBF+ 的障碍、LiDAR、任务与此 MPE 不同。[GCBF+ 双积分器](https://github.com/MIT-REALM/gcbfplus/blob/fb449907bdbf981aa10f0edfecca02663ddc8037/gcbfplus/env/double_integrator.py)、[DGPPO MPE 基类](https://github.com/MIT-REALM/dgppo/blob/9011f494f4e5af215935c8877ea77ab8d9abeb83/dgppo/env/mpe/base.py)。

因此可以说 JAX 图环境工程基础延续 GCBF+；不能说六个任务直接来自 GCBF+，也不能仅凭共享文件推断某个人首次写作全部代码。

### DGPPO / Def-MARL

Def-MARL 同样提供全部六个 MPE 类。[固定版本 README](https://github.com/MIT-REALM/def-marl/blob/82330ac25a95376c14bc086cf66cdada599e0c08/README.md)。直接提取函数体比较，DGPPO `9011f49` 与 Def-MARL `82330ac` 的 `agent_step_euler`、`get_cost`、`state_lim`、`action_lim` 均相同；Spread 也使用相同的距离、未到达目标和动作三项罚。[DGPPO base](https://github.com/MIT-REALM/dgppo/blob/9011f494f4e5af215935c8877ea77ab8d9abeb83/dgppo/env/mpe/base.py)、[Def-MARL base](https://github.com/MIT-REALM/def-marl/blob/82330ac25a95376c14bc086cf66cdada599e0c08/defmarl/env/mpe.py)、[Def-MARL Spread](https://github.com/MIT-REALM/def-marl/blob/82330ac25a95376c14bc086cf66cdada599e0c08/defmarl/env/mpe_spread.py)。

公开历史：

1. DGPPO 的 `ba9474981e137653c3bb827be5f7a0de26559069`（2025-01-22，Songyuan Zhang，`add code`）已经包含 `cmarl/env/mpe/` 下的全部六任务。[提交](https://github.com/MIT-REALM/dgppo/commit/ba9474981e137653c3bb827be5f7a0de26559069)、[当时目录](https://github.com/MIT-REALM/dgppo/tree/ba9474981e137653c3bb827be5f7a0de26559069/cmarl/env/mpe)。
2. 同日 `9011f494f4e5af215935c8877ea77ab8d9abeb83` 将 `cmarl` 重命名为 `dgppo`。只按新路径查看历史会漏掉上一项。[rename 提交](https://github.com/MIT-REALM/dgppo/commit/9011f494f4e5af215935c8877ea77ab8d9abeb83)。
3. Def-MARL 的 `1b6a187cd6a405d62dacdb7ff34b581ba39a5f61`（2025-04-15，Songyuan Zhang，`add code`）加入 `defmarl/env/mpe.py`。[提交](https://github.com/MIT-REALM/def-marl/commit/1b6a187cd6a405d62dacdb7ff34b581ba39a5f61)。

这证明公开仓库中 DGPPO 更早出现这套实现；不证明任务的实际开发/研究顺序，也不足以断言 Def-MARL 的研究首次引入了六任务。公开匿名旧稿的准确版本/日期本次未核实，不据此建立优先权判断。

## 如何描述和引用

建议描述为“采用 DGPPO/Def-MARL 提供的改造版 MPE 安全任务及其 JAX 图环境实现”，同时引用实际复用的仓库版本与任务相关前作。若具体使用 Formation/Line，可补充 Agarwal 等的任务来源；若使用 Target，可补充 InforMARL。OpenAI MPE 提供粒子世界及合作导航背景，但它的 NumPy `World.step()` 并未被 DGPPO MPE 直接调用。[OpenAI core](https://github.com/openai/multiagent-particle-envs/blob/master/multiagent/core.py)、[DGPPO base](https://github.com/MIT-REALM/dgppo/blob/9011f494f4e5af215935c8877ea77ab8d9abeb83/dgppo/env/mpe/base.py)。

MACPO / MAPPO 等链接在 DGPPO README 中用于说明算法基线，不能据此把环境来源也归于这些仓库。[DGPPO README 的 Algorithms](https://github.com/MIT-REALM/dgppo/blob/9011f494f4e5af215935c8877ea77ab8d9abeb83/README.md)。
