# ST-DGCBF 在新服务器从零训练

当前新增场景请看 [Corridor 与 Crossroads 服务器交接](docs/compose-dgcbf/camar-handoff.md)。下文适用于历史 RandomGrid。

**克隆 `codex/compose-dgcbf`，使用 `scratch`。无需迁移旧权重、日志或工作树。** 旧服务器的 CPU 续训已停止，未完成的记录不并入这次实验。本文记录 CAMAR 历史消融的复现流程。各变体的配置与结果见[实验汇总](docs/compose-dgcbf/results.md)，当前方法见[空间补偿与有限步恢复](docs/compose-dgcbf/st-theory-framework.md)。

## 1. 配置环境

使用 Linux、Bash、Git、tmux、Conda 和支持 CUDA 12 的 NVIDIA 驱动。先确认能访问本仓库和公开的 CAMAR 仓库。以下命令在同一个 Bash 中执行，之后均从仓库根目录运行。

```bash
git clone --single-branch -b codex/compose-dgcbf git@github.com:RUBisco0211/dgppo.git
cd dgppo
git rev-parse HEAD
git status --porcelain
nvidia-smi
tmux -V
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n dgppo python=3.10 pip
conda activate dgppo
which python
python -m pip install -r scripts/st_camar/requirements-gpu.txt
python -m pip install --no-deps -e .
python -m pip check
```

已有独立的 dgppo 环境可以跳过创建。确认 Python 位于该环境的 bin 目录。选用专用依赖清单，其中固定了 JAX 0.6.2 与 CAMAR 提交 f39f4c3，单装根目录 requirements.txt 会漏掉 CAMAR。无需复制 third_party 或登录 W&B。启动器启用离线日志、关闭视频，记录提交、工作区状态、包版本和 GPU 信息到 manifest.json。

## 2. 先验证 GPU 和恢复训练

末尾的数字是可用 GPU 编号。启动器在 tmux 中检查 JAX 默认后端、实际执行 GPU 运算，失败即停止该队列。监控与权重检查使用 CPU。先在一张卡上运行小测试。

```bash
bash scripts/st_camar/launch.sh smoke runs/st/gpu-smoke 0
tmux attach -t st-gpu-smoke
```

用 Ctrl-b 然后按 n 切换窗口，Ctrl-b 然后按 d 退出查看。训练输出直接显示在 GPU 窗格。测试用 seed 0 的 joint 从零更新 2 步，保存并恢复，再更新 1 步，最后评估 8 个 episode。等待监控复核后执行下列检查，成功后再启动正式实验。

```bash
cat runs/st/gpu-smoke/status.json
python -c 'import json; s=json.load(open("runs/st/gpu-smoke/status.json")); assert s["status"]=="completed" and s["totals"]["joint"]["episodes"]==8'
```

小测试只检查流程。正式训练的 batch 与评估规模更大，首次启动另查显存。若 JAX 看不到 GPU，检查驱动、CUDA 库路径和设备编号，勿切到 CPU 跑正式实验。

## 3. 正式实验

选择下面一条。三张卡各跑一个 seed，单卡按 seed 0、1、2 串行。也可传两张卡，第一张依次跑 0、2，第二张跑 1。每个 seed 下五组串行，总计 15 次独立训练、150 万次更新。启动器拒绝覆盖已有目录。

```bash
bash scripts/st_camar/launch.sh scratch runs/st/gpu-v1 0 1 2
```

单卡命令为

```bash
bash scripts/st_camar/launch.sh scratch runs/st/gpu-v1 0
```

| 组名 | 算法 | θ | H |
|---|---|---:|---:|
| compose | 原空间补偿 | 1 | 0 |
| recovery | 仅增加恢复条件 | 1 | 8 |
| joint | 瞬时裕度与恢复联合约束 | 0.7 | 8 |
| theta | 仅增加瞬时裕度限制 | 0.7 | 0 |
| dgppo | 原 DGPPO | — | — |

CamarRandomGrid V4，4 agents，obs=8，128 步，三网络均用两层 GNN，128 个训练环境，batch 16384，32 个训练期评估环境。每组从随机初始化开始，全程使用该组判据。按历史 V4 设置，更新索引 0–50000 用 CBF 权重 0.6，在新服务器本地生成并恢复 50001 快照，索引 50001–99999 用 1.2。train.py 的 steps 包含终点，最终统一取 100000 快照。每 2500 步评估、5000 步存档，阶段结束另存完整快照。两阶段均使用相同的重启协议，不假定跨机器逐位复现。

仅当另行复现旧的短程微调时才用 `continue`，它需要 logs/camar_v4_vh2/CamarRandomGrid 下两种算法各三个 seed 的 100000 完整快照和配置，终点为 101000。此次从零实验跳过此模式。

## 4. 监控与异常

```bash
tmux attach -t st-gpu-v1
nvidia-smi
cat runs/st/gpu-v1/status.json
cat runs/st/gpu-v1/seed0/status.json
```

watch 窗口每 40 秒核对进度。若新服务器已能通过 Codex 向目标会话发消息，启动前先实际测试 `codex queue --thread "$CODEX_THREAD_ID" --message "CAMAR 通路测试，非实验结果"`，确认收到后在启动 shell 中执行 `export ST_NOTIFY_THREAD="$CODEX_THREAD_ID"`。默认只写本地状态，不假设能跨服务器回调。通知失败最多尝试三次，发送成功才写标记。

根状态为 completed、errors 为空、每组 totals.episodes 为 768 才算完成。核对 first_metric_differences 与各 seed 的 initial_differences，出现差异时先检查首批采样及运行环境。单阶段超时 72 小时，最终评估超时 30 分钟。失败会中止对应 GPU 队列。保留失败目录、配置、最近完整快照和报错信息，排查后用新目录重跑。启动器只自动衔接两个阶段，不自动恢复中断作业。

## 5. 需要带回的结果

在新服务器原仓库根目录、dgppo 环境中执行。打包程序会读取本次训练的可信 pickle 快照，复核计数器及逐轨迹结果。

```bash
python scripts/st_camar/pack.py runs/st/gpu-v1
python scripts/st_camar/pack.py runs/st/gpu-v1 --full
(cd runs/st && sha256sum -c gpu-v1-report.tar.gz.sha256 gpu-v1-full.tar.gz.sha256)
```

- **优先传回** `runs/st/gpu-v1-report.tar.gz` 和同名 .sha256。包含环境清单、根状态、各 seed 的命令与门控统计、30 份阶段配置和 15 份逐轨迹评估 JSON。若只方便先发一个文件，发根 status.json 可看汇总。
- **留在新服务器** `gpu-v1-full.tar.gz` 和校验文件，包含报告、逐步 training_metrics.jsonl 以及每组 50001、100000 的 actor、Vl、Vh、trainer_state 和迭代标记。后续复评或续训时再传。分析确认前保留原运行目录及 W&B 离线记录，完整包不含中间周期快照和 W&B。
- **如果失败**，发根状态、对应 seed 状态、manifest.json 和 tmux 末尾报错。不要将模型、离线日志或密钥提交到 Git。

最终评估统一使用确定性策略和 seed 15261 的 256 个场景，核对初始图哈希。任务完成率按末帧全员 on_goal 计算，碰撞率按全轨迹任意返回 cost 为正计算，两者可以重叠。逐训练 seed 配对比较 recovery 与 compose、joint 与 recovery，并参考 theta 和 dgppo。同步检查无碰撞完成率、全程安全 agent 比例、奖励、正 cost 总和 P95/最大值和移动距离。每组 768 条记录复用同一批场景，不能视作 768 个独立场景。

历史失败尝试见 [failed-attempts](docs/compose-dgcbf/failed-attempts/README.md)。实验约定见 [AGENTS.md](AGENTS.md)。
