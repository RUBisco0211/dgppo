"""Summarize paired MPESpread train-3/eval-5 JSON results."""

import argparse
import json
from pathlib import Path

import numpy as np


def load(path):
    data = json.loads(path.read_text())
    assert data['training_agents'] == 3 and data['evaluation_agents'] == 5
    assert data['episode_count'] == 32 and data['seed'] == 1234
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--old-compose', type=Path, required=True)
    parser.add_argument('--new', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = [load(path) for path in (args.baseline, args.old_compose, args.new)]
    labels = ('DGPPO', 'compose_dgppo（旧版）', 'compositional_dgppo（新版）')

    lines = [
        '# MPESpread：训练 3 智能体，评估 5 智能体',
        '',
        '三种方法均使用 seed 0、3 智能体和 100,000 iter 的最终 checkpoint；'
        '在 5 智能体、3 障碍物、面积 1.5、128 步环境中，以相同的 seed 1234 '
        '生成 32 个初始场景，使用确定性 actor。新方法与原版的训练预算相同。',
        '',
        '| 方法 | 平均 reward ↑ | 平均累计正 cost ↓ | 碰撞轨迹 ↓ | '
        '安全智能体比例 ↑ | 0.05 内到达目标比例 ↑ | 全部目标到达轨迹 ↑ |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for label, data in zip(labels, runs):
        lines.append(
            f"| {label} | {data['reward_mean']:.4f} | {data['cost_mean']:.4f} | "
            f"{data['unsafe_episode_count']}/32 | {data['safe_agent_fraction']:.1%} | "
            f"{data['reach_fraction_at_0.05']:.1%} | "
            f"{data['full_reach_count_at_0.05']}/32 |")

    baseline, _, new = runs
    lines.extend(['', '## 新版相对原版的配对差值', ''])
    rng = np.random.default_rng(1234)
    samples = rng.integers(0, 32, size=(10000, 32))
    for name, per_episode in (
        ('reward', lambda d: [ep['reward'] for ep in d['episodes']]),
        ('累计正 cost', lambda d: [ep['cost'] for ep in d['episodes']]),
        ('0.05 内目标到达比例', lambda d: [
            np.mean(np.asarray(ep['min_goal_distances']) <= 0.05)
            for ep in d['episodes']]),
    ):
        difference = np.asarray(per_episode(new)) - np.asarray(per_episode(baseline))
        lower, upper = np.quantile(difference[samples].mean(axis=1), (0.025, 0.975))
        lines.append(f'- {name}：{difference.mean():+.4f}；配对场景 bootstrap 95% 区间 '
                     f'[{lower:+.4f}, {upper:+.4f}]。')

    lines.extend([
        '',
        '这里的 cost 是每步对所有 agent 和 cost 通道取最大正值、再沿 128 步求和；'
        '碰撞轨迹指至少一个 agent 的 cost 大于 1e-6。到达比例基于每个目标在整条轨迹中'
        '与最近 agent 的最小距离，阈值 0.05。配对区间仅反映这 32 个场景的采样差异，'
        '不能覆盖训练随机种子差异。',
        '',
        f'原始逐轨迹数据：[{args.baseline.name}](../../runs/MPESpread/{args.baseline.name})、'
        f'[{args.old_compose.name}](../../runs/MPESpread/{args.old_compose.name})、'
        f'[{args.new.name}](../../runs/MPESpread/{args.new.name})。',
        '',
    ])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text('\n'.join(lines))
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
