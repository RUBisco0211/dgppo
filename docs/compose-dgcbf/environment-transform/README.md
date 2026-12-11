# 环境调研与适配

集中保存 DGPPO 与当前 `compositional_local_dgppo` 的环境来源、benchmark 选型和适配分析。各报告保留核查日期与代码基线，源码审查、适配设计和实际运行结果分开表述。

## 文档索引

| 文档 | 内容 |
| --- | --- |
| [MPE 环境来源](mpe-environment-provenance.md) | OpenAI MPE、InforMARL、GCBF+、DGPPO、Def-MARL 之间的任务设计与实现关系 |
| [JAX 多智能体 benchmark 调研](jax-multiagent-benchmark-survey.md) | 本地两方法的环境需求、候选工作量、JaxRobotarium 系列级适配清单 |
| [JAX 连续动作安全 MARL benchmark 调研](jax-safe-marl-benchmark-survey.md) | 原生带安全约束/cost 设定的 JAX 连续多智能体基准（GCBF+、PowerZooJax DERs、Waymax/V-Max 等）、排除项核查与双方法适配分析 |
| [VMAS 环境调研](vmas-environment-survey.md) | VMAS 场景、安全通道、JAX/Physax 移植成本、JaxVMAS 实际覆盖范围 |

## 实现状态（2026-12-11）

- CAMAR 适配层已由提交 `935de7d` 加入，注册了 `CamarRandomGrid`、`CamarCorridor`、`CamarCrossroads`、`CamarDiffDriveRandomGrid`；实现见 [CAMAR 环境目录](../../../dgppo/env/camar/)，检查用例见 [test_camar_env.py](../../../tests/test_camar_env.py)。这些是同一导航任务系列的配置/动力学变体，不计为四种不同协作机制。
- 原生安全 benchmark 的调研报告已由提交 `2547696` 加入，见上表的安全 MARL 报告。
- 较早报告中的“待适配”或推荐顺序描述对应各自核查时点；当前接口支持范围以[环境注册](../../../dgppo/env/__init__.py)和[两方法支持检查](../../../dgppo/algo/compose_dgppo.py)为准。代码已加入不代表所有候选或正式训练已验证，本次文档整理没有重跑训练。

## 当前筛选原则

- 以同一系列的多个不同协作任务为单位选型，避免只接一两个孤立场景。
- 不新增与现有 MPESpread 任务重复的 SimpleSpread；地图、人数和动力学变体不冒充独立任务类型。
- 两方法共用相同的观测信息、奖励、安全定义、物理与评测协议。
- 优先复用已有逐智能体安全约束；区分独立 cost、奖励中的碰撞罚、安全过滤器和全局共享约束。
- 对非 JAX 库明确移植成本；不把配置建议、源码修复计划称为已跑通。

方法与实验入口见[上级目录](../README.md)、[当前方法说明](../compositional-dgcbf.md)。
