# JaxMARL 局部导航环境选型

核查 [JaxMARL 注册表](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/registration.py)及其可选 JaxRobotarium 环境。筛选条件为连续控制、各自目标、机器人互避、静态避障和有限感知。

| 环境 | 适用性与依据 |
|---|---|
| [jaxnav](https://github.com/FLAIROx/JaxMARL/tree/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav) | 首选。连续目标线速度、角速度，随机栅格障碍，雷达感知地图和其他机器人，无需通信。 |
| [JaxRobotarium_navigation](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/scenarios/navigation.py#L116-L176) | 实机衔接。每车自己的位姿和目标向量共 5 维，记录碰撞和越界，但没有邻居和障碍观测。需要补感知和障碍场景。[连续接口](https://github.com/GT-STAR-Lab/JaxRobotarium/blob/6200711f6fb98015579af3e7a534bcfb8bcb69af/jaxrobotarium/robotarium_env.py#L235-L247)声明 5 维，解码注释预期二维，接入时核对。 |
| [MPE_simple_spread_v3](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple_spread.py#L16-L120) | 可切连续动作。协作覆盖地标，默认可见所有地标和其他智能体相对位置，地标不可碰撞。须改任务和感知。 |
| [MPE_simple_facmac 系列](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple_facmac.py#L55-L168) | 连续追捕，捕获有正奖励。另见[视野计算](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/mpe/simple_facmac.py#L302-L308)，距离求和未指定实体维度，无法直接当作逐邻居半径掩码。 |

## JaxNav 对安全算法的影响

- [局部观测和集中状态](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/jaxnav_env.py#L515-L578)分别可供 Actor 与 Critic。默认 205 维来自 200 束雷达、自身线速度和角速度、目标距离和方位、奖励混合系数。雷达首回波无法直接提供邻居编号、相对速度。按束或扇区编码适合局部注意力。若 CBF 使用邻车真值，应单独披露安全层所需观测。
- [速度更新](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/jaxnav_env.py#L598-L615)在每步限制加速度再限制速度，默认步长 0.1 s。[动作空间](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/jaxnav_env.py#L769-L780)角速度写死为 ±π/6，执行上限默认 0.6 rad/s。需按实际可达速度推导安全条件。
- [碰撞与统计](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/jaxnav_env.py#L266-L390)区分 AgentC、MapC、GoalR 和 TimeO。默认碰撞后该车停止，队伍不一定立即终止。统计整队无碰撞成功时，应跨步累计事件。

## 最小验证

CPU、JAX 0.6.2、JaxMARL 3f4f3d3f。对每个环境用种子 0 重置，再用种子 1 执行一个动作。4 车随机图和下列 5 个固定图均返回每车 205 维观测和上述统计键。没有训练或评估成功率。出现地图目标距离截断与 JAX 整型转布尔的兼容性警告。

~~~python
import jax
import jax.numpy as jnp
import jaxmarl
from jaxmarl.environments.jaxnav import make_jaxnav_singleton

def check(env):
    obs, state = env.reset(jax.random.PRNGKey(0))
    actions = {a: jnp.array([0.1, 0.0]) for a in env.agents}
    out = env.step(jax.random.PRNGKey(1), state, actions)
    jax.block_until_ready(out)
    print(env.num_agents, obs[env.agents[0]].shape, out[4].keys())

check(jaxmarl.make("jaxnav", num_agents=4))
for name in ["BlankCross4", "Corridor4", "Corridor8", "CircleCross", "Chicane4"]:
    check(make_jaxnav_singleton(name, map_id="Grid-Rand-Poly"))
~~~

单独调用 `make_jaxnav_singleton("BlankCross4")` 时，[固定场景默认值](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/jaxnav_singletons.py#L21-L62)是 `Grid-Rand`，首次 step 触发 [check_agent_map_collision](https://github.com/FLAIROx/JaxMARL/blob/3f4f3d3fc5de08cf179b6dae7db68d40abe85b5f/jaxmarl/environments/jaxnav/maps/map.py#L218-L221) 的 NotImplementedError。改用多边形车体会改变几何假设。固定场景的奖励混合系数默认也与随机图不同，比较时建议统一配置或报告到达、碰撞等独立指标。
