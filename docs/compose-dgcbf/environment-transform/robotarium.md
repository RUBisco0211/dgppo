# Robotarium 远程实验对模型设计的影响

范围为 Georgia Tech 的 GTernal 差速地面机器人 Python 接口。远程规则见[官方 FAQ](https://www.robotarium.gatech.edu/faqs)和[官方 Python 指南](https://github.com/robotarium/robotarium_python_simulator/blob/2b1b6136a242c164e53081b794ebf10d904cbaae/Robotarium_Python_Guide.pdf)。以下模拟器实现对应提交 `2b1b6136`，尚未做远程实测。

## 模型与依赖

- [官方 README 的 Submission Dependencies](https://github.com/robotarium/robotarium_python_simulator#submission-dependencies)指向[提交环境的库清单](https://github.com/robotarium/robotarium_python_simulator/blob/2b1b6136a242c164e53081b794ebf10d904cbaae/libraries.txt)。列有 torch 2.10.0、NumPy 2.2.6、SciPy 1.15.3 和 CVXOPT 1.3.2，未见 JAX、Flax 或 Jraph。建议保留 CAMAR 的 JAX 训练，单独导出 Actor 并用 CPU 上的 PyTorch 或 NumPy 对齐推理。用同一批轨迹逐步核对观测归一化、动作缩放和 GRU 状态。
- 指南第 9–12 页说明可提交多个自定义文件并指定入口，不上传平台模拟器。公开材料未确认权重文件扩展名、大小限制或 GPU 配额。部署前在提交界面核实。
- 指南第 28–31 页列出实机 1–20 台，场地 3.2 m × 2 m。单步约 33 ms，计算慢会拉长周期，0.5 s 未收到新命令时机器人暂停。建议以整队构图、推理、安全处理和命令生成的高分位总耗时做测试。

## 观测与执行

官方 FAQ 的 Controls 和 General 说明可以读取整队位姿，并用邻接矩阵或感知半径定义拓扑。[Python API](https://github.com/robotarium/robotarium_python_simulator/blob/2b1b6136a242c164e53081b794ebf10d904cbaae/rps/robotarium.py#L213-L236)每步读取一次位姿。建议对每个智能体单独限制输入，局部观测、GNN 聚合、安全层分别注明可见信息。若需要邻居速度，需明确估计方式并在训练中复现。集中读取位姿后按图计算可验证局部策略在实机上的闭环行为，不能据此宣称验证了机载无线多跳通信。

## 安全性和动力学

接口接受前向速度和角速度。按[轮速换算和限幅](https://github.com/robotarium/robotarium_python_simulator/blob/2b1b6136a242c164e53081b794ebf10d904cbaae/rps/robotarium_abc.py#L156-L174)和[平台参数](https://github.com/robotarium/robotarium_python_simulator/blob/2b1b6136a242c164e53081b794ebf10d904cbaae/rps/robotarium_abc.py#L20-L30)，不触发轮速饱和需同时满足

\[
|v-0.055\omega|\le 0.20,\quad |v+0.055\omega|\le 0.20.
\]

建议在 CAMAR 直接复现差速模型和轮速限制。若沿用单积分器，[官方前视点映射](https://github.com/robotarium/robotarium_python_simulator/blob/2b1b6136a242c164e53081b794ebf10d904cbaae/rps/utilities/transformations.py#L97-L139)默认前移 0.05 m，需核对控制点、碰撞检测点与车体，额外处理保持时间和跟踪误差。

[模拟器碰撞检查](https://github.com/robotarium/robotarium_python_simulator/blob/2b1b6136a242c164e53081b794ebf10d904cbaae/rps/robotarium_abc.py#L177-L202)对前移 0.025 m 的点检查 0.135 m 阈值。指南第 29 页建议至少 0.15 m 的间距。FAQ 允许自定义避碰，仿真检查检出碰撞会拒绝提交。建议报告最小间距、到达率、轮速饱和率和可观测的安全层干预率，区分原策略与有保护的系统表现。
