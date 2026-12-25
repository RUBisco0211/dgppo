# DGPPO 多无人机实机验证的通信条件

Choi 等人，[Safe and Scalable Multi-Drone Payload Transport via CBF-Based Reinforcement Learning With Zero-Shot Sim-to-Real Transfer](https://doi.org/10.1109/LRA.2026.3715346)，IEEE RA-L 2026。[预印本](https://arxiv.org/abs/2607.20665)和[配套代码](https://github.com/JY-HIM4U/DGPPO_MRTransport/tree/6eab9aebbbba55a125ea0ce661aa4005915fc047)可公开查阅。

## 实机验证覆盖了哪些环节

- [第 IV-B 节](https://arxiv.org/pdf/2607.20665#page=3)采用 DGPPO 训练共享参数策略。各智能体使用局部图观测，GRU 维护历史记忆。
- [第 VI-B 节，第 6 页](https://arxiv.org/pdf/2607.20665#page=6)说明中央计算机负责状态估计与记录。作者用 “decentralized execution is emulated by providing local observation to each agent’s policy” 描述分散执行。策略以 10 Hz 输出平面加速度，积分得到航点，Crazyflie 2.1 的机载 PID 跟踪航点。论文未交代 Actor 的物理运行位置、每周期的无线传输次数或端到端延迟。
- [第 VI-B、VI-C 节，第 7 页](https://arxiv.org/pdf/2607.20665#page=7)报告了 3 至 6 机单组测试与 5 加 3 机双组吊运。6 机困难场景降低了障碍密度，且最终位置误差为 0.5 m，未达到 0.30 m 的任务阈值。
- [第 V 节定理 1](https://arxiv.org/pdf/2607.20665#page=4)要求跟踪误差有界、约束和观测变化满足给定界、初始条件满足收紧后的约束且决策时刻保持其前向不变性。第 VI-B 节报告的平均跟踪误差不能代替全时刻误差上界。

## 双层 GNN 与通信

[公开示例配置](https://github.com/JY-HIM4U/DGPPO_MRTransport/blob/6eab9aebbbba55a125ea0ce661aa4005915fc047/pretrained/VMASCollaborativeTransportLidar_dgppo_seed0/config.yaml#L50-L75)中 Actor 使用两层 GNN 和一层 GRU。[仿真环境](https://github.com/JY-HIM4U/DGPPO_MRTransport/blob/6eab9aebbbba55a125ea0ce661aa4005915fc047/dgppo/env/vmas_lidar/vmas_collaborative_transport_lidar.py#L940-L955)按距离构造通信边。[作者说明](https://github.com/JY-HIM4U/DGPPO_MRTransport/blob/6eab9aebbbba55a125ea0ce661aa4005915fc047/README.md#L123-L141)将该权重定位为可运行示例。无法据此确认实机权重版本或飞行器间的通信协议。

[第 VI-A.5 节，第 6 页](https://arxiv.org/pdf/2607.20665#page=6)的五机仿真每种条件测试 100 回合。无额外丢消息、2% 和 5% 消息丢失下，安全率分别为 76.2%、72.4% 和 61.4%。该对照没有改变 GNN 层数，无法将差值单独归因于第二跳。

**对本项目的建议**　先确定机载能直接测到哪些量，哪些量必须来自邻居或外部定位。比较策略时固定信息来源，再单独改变通信轮数、延迟和丢消息率。若全部所需输入已在本机，图上的两次聚合可以在本机完成。若中间特征只能由邻机生成，才需要等待邻机传回。
