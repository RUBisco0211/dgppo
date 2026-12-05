"""Render a collision-free MPESpread evaluation rollout with clear paths."""

import argparse
import functools
import json
from pathlib import Path

import jax
import jax.random as jr
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Circle
import numpy as np
import yaml

from dgppo.algo import make_algo
from dgppo.env import make_env
from dgppo.trainer.utils import test_rollout
from dgppo.utils.utils import jax_jit_np


COLORS = ('#1f77b4', '#ff7f0e', '#9467bd', '#17becf',
          '#8c564b', '#e377c2', '#4c78a8')


def render_paths(agents, goals, obstacles, out_prefix, n_agents, episode_index, png_only=False):
    fig, ax = plt.subplots(figsize=(7, 7), dpi=100)
    ax.set_xlim(-0.03, 1.53)
    ax.set_ylim(-0.03, 1.53)
    ax.set_aspect('equal')
    ax.set_xticks(np.arange(0, 1.51, 0.25))
    ax.set_yticks(np.arange(0, 1.51, 0.25))
    ax.grid(alpha=0.18, lw=0.7)
    ax.set_title(f'3→{n_agents} agents · eval scene {episode_index}', fontsize=13, pad=20)

    for xy in obstacles:
        ax.add_patch(Circle(xy, 0.05, facecolor='#a50000',
                            edgecolor='#640000', linewidth=1.2, zorder=5))
    for xy in goals:
        ax.add_patch(Circle(xy, 0.05, facecolor='#b8efb4',
                            edgecolor='#15803d', linewidth=1.5, zorder=3))
    trails, circles, labels = [], [], []
    for idx in range(n_agents):
        color = COLORS[idx % len(COLORS)]
        ax.plot(*agents[0, idx], marker='x', markersize=7, color=color, zorder=4)
        trail, = ax.plot([], [], color=color, linewidth=2, alpha=0.85, zorder=2)
        circle = Circle(agents[0, idx], 0.05, facecolor=color,
                        edgecolor='white', linewidth=0.9, zorder=6)
        ax.add_patch(circle)
        label = ax.text(*agents[0, idx], str(idx), color='white', fontsize=8,
                        ha='center', va='center', weight='bold', zorder=7)
        trails.append(trail)
        circles.append(circle)
        labels.append(label)
    step_label = ax.text(0.02, 1.015, '', transform=ax.transAxes, fontsize=10)
    fig.text(0.5, 0.015, 'Colored lines: agent paths    Green: goals    Red: obstacles    ×: starts',
             ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.035, 1, 1))

    def update(frame):
        for idx in range(n_agents):
            path = agents[:frame + 1, idx]
            trails[idx].set_data(path[:, 0], path[:, 1])
            circles[idx].center = agents[frame, idx]
            labels[idx].set_position(agents[frame, idx])
        step_label.set_text(f'Step {frame:03d}/{len(agents) - 1:03d}')

    update(len(agents) - 1)
    fig.savefig(out_prefix.with_suffix('.png'), dpi=140)
    if not png_only:
        animation = FuncAnimation(fig, update, frames=len(agents), interval=100,
                                  blit=False)
        animation.save(out_prefix.with_suffix('.gif'), writer=PillowWriter(fps=10),
                       dpi=100)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--num-agents', type=int, required=True)
    parser.add_argument('--episode-index', type=int, required=True)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--png-only', action='store_true')
    args = parser.parse_args()

    with (args.run / 'config.yaml').open() as file:
        config = yaml.load(file, Loader=yaml.UnsafeLoader)
    if config.env != 'MPESpread':
        raise ValueError('Only MPESpread is supported')
    if not 0 <= args.episode_index < 1000:
        raise ValueError('episode-index must be in [0, 1000)')

    env = make_env('MPESpread', num_agents=args.num_agents, num_obs=config.obs)
    algo = make_algo(
        algo=config.algo, env=env, node_dim=env.node_dim,
        edge_dim=env.edge_dim, state_dim=env.state_dim,
        action_dim=env.action_dim, n_agents=env.num_agents,
        actor_gnn_layers=config.actor_gnn_layers,
        Vl_gnn_layers=config.Vl_gnn_layers,
        Vh_gnn_layers=config.Vh_gnn_layers,
        seed=config.seed, use_rnn=config.use_rnn,
        rnn_layers=config.rnn_layers, use_lstm=config.use_lstm,
        alpha=config.alpha, cbf_eps=config.cbf_eps,
        cbf_weight=config.cbf_weight,
    )
    algo.load(str(args.run / 'models'), args.checkpoint)
    rollout_fn = jax_jit_np(functools.partial(
        test_rollout, env, jax.jit(algo.act), algo.init_rnn_state,
        stochastic=False))
    key = jr.split(jr.PRNGKey(args.seed), 1000)[args.episode_index]
    rollout = rollout_fn(key)
    agents = np.asarray(rollout.graph.env_states.agent)[:, :, :2]
    goals = np.asarray(rollout.graph.env_states.goal)[0, :, :2]
    obstacles = np.asarray(rollout.graph.env_states.obs)[0, :, :2]
    costs = np.asarray(rollout.costs)
    episode_cost = float(np.maximum(costs, 0).max(axis=(-2, -1)).sum())
    goal_distances = np.linalg.norm(
        goals[None, :, None, :] - agents[:, None, :, :], axis=-1)
    min_goal_distances = goal_distances.min(axis=(0, 2))
    if episode_cost > 0 or max(min_goal_distances) > 0.05:
        raise ValueError(f'Scene {args.episode_index}: collision or incomplete goals; '
                         f'cost={episode_cost}, max_goal_distance={max(min_goal_distances)}')

    obs_clearance = float(np.linalg.norm(
        agents[:, :, None, :] - obstacles[None, None, :, :], axis=-1).min() - 0.1)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f'local-110k-3to{args.num_agents}-epi{args.episode_index:02d}-paths'
    summary = {
        'checkpoint': args.checkpoint,
        'seed': args.seed,
        'episode_index': args.episode_index,
        'training_agents': config.num_agents,
        'evaluation_agents': args.num_agents,
        'reward': float(np.asarray(rollout.rewards).sum()),
        'cost': episode_cost,
        'min_goal_distances': min_goal_distances.tolist(),
        'min_obstacle_clearance': obs_clearance,
        'obstacles': obstacles.tolist(),
    }
    print(summary, flush=True)
    render_paths(agents, goals, obstacles, stem, args.num_agents, args.episode_index,
                 png_only=args.png_only)
    stem.with_suffix('.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(f'SAVED {stem}.png' + ('' if args.png_only else f' and {stem}.gif'), flush=True)


if __name__ == '__main__':
    main()
