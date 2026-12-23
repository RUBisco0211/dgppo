# CAMAR 服务器交接 · Corridor 与 Crossroads

在新服务器上从零训练 `CamarCorridor`（窄道会车）和 `CamarCrossroads`（十字路口）。沿用 [RandomGrid V4](results.md) 的训练实现、两阶段更新和配对评估。两个场景独立运行，无需复制 RandomGrid 权重。

**完整复现**按下文默认命令执行，每个场景 5 组 × 3 个训练 seed，共 30 次训练。**只做论文主对比**时，在下文所有启动命令的 `--env 场景名` 后、`smoke` 或 `scratch` 前加 `--main-only`，保留 Compose、Recovery 和 DGPPO，共 18 次训练。两种方案选一种即可。Theta 和 Joint 仅用于复现历史消融。

## 1. 在新服务器准备独立副本

使用 Linux、Bash、Git、tmux、Conda、支持 CUDA 12 的 NVIDIA 驱动。以下命令在同一 Bash 中执行，检查失败就停止。仅在**新克隆的实验目录**中还原训练代码，保留新启动器。RandomGrid 的 Compose 和 Recovery 运行清单记录了提交 `a00e11a`。后来的 `cac9dd7` 改了 PPO 回放时的 RNN 分段初态，直接用分支最新训练代码会引入额外变量。

```bash
git clone --single-branch -b codex/compose-dgcbf git@github.com:RUBisco0211/dgppo.git dgppo-camar-v4 &&
cd dgppo-camar-v4 &&
git rev-parse HEAD &&
git status --porcelain
```

确认当前在新副本根目录，工作区干净。以下命令只改新副本中的训练文件，后续不要在该副本执行 pull 或提交这些改动。

```bash
ref=a00e11aab99105e01ee20f209947bb86f7ae819b
test -z "$(git status --porcelain)" &&
git restore --source="$ref" --worktree -- train.py dgppo &&
git diff --exit-code "$ref" -- train.py dgppo &&
git hash-object dgppo/algo/informarl.py
```

最后一行应为 `de3ab79eacf5bb6401dbc4ab45fbe7997c07cf98`。本次交接版本相对 HEAD 预期只有 `dgppo/algo/informarl.py` 被修改。启动器将脚本提交、工作区状态、该文件哈希（`actor_source`）、依赖与设备写进每个运行目录的 `manifest.json`。

```bash
nvidia-smi
tmux -V
source "$(conda info --base)/etc/profile.d/conda.sh"
conda create -y -n dgppo python=3.10 pip  # 已有专用环境时跳过此行
conda activate dgppo
command -v python
test "$(command -v python)" = "$CONDA_PREFIX/bin/python"
python -m pip install -r scripts/st_camar/requirements-gpu.txt
python -m pip install --no-deps -e .
python -m pip check
bash -n scripts/st_camar/launch.sh
python -m unittest discover -s tests -p 'test_st_camar*.py'
```

专用依赖清单固定 JAX 0.6.2 和 CAMAR 提交 `f39f4c3`，需要能访问 GitHub。W&B 使用离线模式，关闭视频。无需复制本机的 third_party、日志或凭据。

## 2. 核验通知和两阶段小测试

按 [实验约定](../../AGENTS.md) 先完成训练外围检查，并在新服务器核验通知能回到负责本次运行的会话。下例使用启动器内置的 Codex 队列通路。使用新服务器当前会话的 ID，确认实际收到测试消息后再执行 export。未传入目标时监控只记录本地状态。

```bash
codex queue --thread "${CODEX_THREAD_ID:?请在目标 Codex 会话内执行}" --message "CAMAR 通知测试，仅核验回执，未启动训练。"
export ST_NOTIFY_THREAD="$CODEX_THREAD_ID"
```

以下假设有两张空闲卡，GPU 0 跑 Corridor，GPU 1 跑 Crossroads。启动器异步返回。单卡时两条命令末尾都写实际卡号，每次等前一个任务完成后再启动下一个。每次使用新的运行目录。

```bash
bash scripts/st_camar/launch.sh --env CamarCorridor smoke runs/st/corridor-smoke 0
bash scripts/st_camar/launch.sh --env CamarCrossroads smoke runs/st/crossroads-smoke 1
```

每个小测试先验证 JAX 实际使用 GPU，然后跑 seed 0，更新 2 次，保存并从快照 2 恢复，再更新 1 次，最后用快照 3 评估 8 个回合。完整方案测 Joint，主对比方案测 Recovery。等两边都结束再执行下列检查，确认通过后才启动正式任务。

```bash
python - <<'PY'
import json, pathlib
for name, env in [('corridor', 'CamarCorridor'), ('crossroads', 'CamarCrossroads')]:
    root = pathlib.Path(f'runs/st/{name}-smoke')
    s = json.loads((root/'status.json').read_text())
    assert s['status'] == 'completed' and not s['errors'] and s['environment'] == env, s
    arm = 'recovery' if s['main_only'] else 'joint'
    assert s['totals'][arm]['episodes'] == 8
    print(env, arm, 'OK')
PY
```

## 3. 从零训练

```bash
git diff --exit-code a00e11a -- train.py dgppo
bash scripts/st_camar/launch.sh --env CamarCorridor scratch runs/st/corridor-v1 0
bash scripts/st_camar/launch.sh --env CamarCrossroads scratch runs/st/crossroads-v1 1
```

每个场景可传 1–3 个 GPU 编号。单卡串行跑 seed 0、1、2。两卡时第一张跑 0、2，第二张跑 1。三卡时每张跑一个 seed。同一个 seed 的各方法在同一张卡上串行。尽量使用同型号 GPU，记录设备差异，跨设备不保证逐位复现。不要省略 `--env`，默认值仍是 `CamarRandomGrid`。`continue` 专用于旧 RandomGrid 续训。

| 组别 | 算法 | comp-margin-frac | recovery-horizon |
|---|---|---:|---:|
| compose | compositional_local_dgppo | 1.0 | 0 |
| recovery | compositional_local_dgppo | 1.0 | 8 |
| dgppo | dgppo | 不适用 | 不适用 |
| joint（历史消融） | compositional_local_dgppo | 0.7 | 8 |
| theta（历史消融） | compositional_local_dgppo | 0.7 | 0 |

- 每回合 128 步，4 个智能体，`--obs 8` 表示每个智能体最多观察最近 8 个障碍物。训练环境 128，batch 16384，训练期评估环境 32。Actor、Vl、Vh 各用 2 层 GNN，单层 GRU，分段长度 16。
- Actor 学习率 0.0003，两个 critic 均为 0.001，无衰减。α = 10，CBF ε = 0.01，关闭自动 CBF 调度。每 2500 步评估，每 5000 步保存，阶段末另存完整快照。
- 更新索引 0–50000 用权重 0.6，从本组快照 50001 恢复优化器和计数器，索引 50001–99999 用 1.2。`--steps` 包含终点，两个阶段分别传 50000 和 99999。统一评估 **100000** 快照。
- 保留[各场景原生动力学和边界处理](../../dgppo/env/camar/scenarios.py)。两个新场景的步长为 0.08 秒，边界计入代价。RandomGrid 为 0.03 秒，边界不计入代价。H = 8 连同首步最多覆盖 9 步，分别为 0.72 和 0.27 秒。保持 α 和 H 不变，按场景分别比较各方法。

## 4. 监控、验收与回传

```bash
tmux list-sessions
tmux attach -t st-corridor-v1
# Ctrl-b n 切换窗口，Ctrl-b d 离开。另一会话为 st-crossroads-v1
nvidia-smi
cat runs/st/corridor-v1/status.json
cat runs/st/crossroads-v1/status.json
```

训练输出直接显示在 GPU 窗格。watch 每 40 秒核验进度，完成或异常时通知，最多尝试三次。单阶段训练超时 72 小时，最终评估超时 30 分钟。失败后保留原目录、对应 seed 的 status.json、最新完整快照和窗格报错。启动器自动衔接两个阶段，意外中断后不会自动续跑或覆盖旧目录。

每个场景根状态应为 `completed`，`errors` 为空，`totals` 中每组有 768 个回合。检查 `first_metric_differences` 及各 seed 的 `initial_differences`。如有差异，先查首批采样、配置和设备。

每个训练 seed 都用确定性策略评估同一批 256 个初始场景，评估 seed 15261。同一环境内各组和各 seed 的 `scene_hash` 必须相同。768 是复用场景后的轨迹数。按训练 seed 报均值和样本标准差，重点比较 Recovery 与 Compose 的无碰撞完成率，同时给出末帧全员到达率和全程任一步出现正 cost 的比例。无碰撞完成要求末帧全员到达且全程无正 cost。

在原服务器仓库根目录打包，脚本会读取本次运行的可信快照，复核计数和评估文件。打包前不要移动目录。

```bash
for name in corridor-v1 crossroads-v1; do
    python scripts/st_camar/pack.py "runs/st/$name" &&
    python scripts/st_camar/pack.py "runs/st/$name" --full &&
    (cd runs/st && sha256sum -c "$name-report.tar.gz.sha256" "$name-full.tar.gz.sha256") || break
done
```

先传回两个 `*-report.tar.gz` 和对应 `.sha256`，包含运行清单、状态、命令、配置和逐轨迹评估。服务器上保留 `*-full.tar.gz` 及校验文件，包含额外的训练指标与 50001、100000 快照。分析确认前保留原目录和 W&B 离线记录，完整包不含其他周期快照或 W&B。
