"""Evaluate MPELine or MPEFormation on paired deterministic initial scenes."""

import argparse
import functools
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import yaml

from dgppo.algo import make_algo
from dgppo.env import make_env
from dgppo.trainer.utils import test_rollout
from dgppo.utils.utils import jax_jit_np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--env', choices=('MPELine', 'MPEFormation'), default='MPELine')
    parser.add_argument('--checkpoint', default='100001')
    parser.add_argument('--num-agents', type=int, default=None)
    parser.add_argument('--episodes', type=int, default=64)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()
    if not 1 <= args.episodes <= 1000:
        raise ValueError('episodes must be between 1 and 1000')

    with (args.run / 'config.yaml').open() as file:
        config = yaml.load(file, Loader=yaml.UnsafeLoader)
    if config.env != args.env:
        raise ValueError(f'Run environment {config.env} differs from requested {args.env}')
    eval_agents = config.num_agents if args.num_agents is None else args.num_agents
    env = make_env(args.env, num_agents=eval_agents, num_obs=config.obs)
    algo = make_algo(
        algo=config.algo, env=env, node_dim=env.node_dim,
        edge_dim=env.edge_dim, state_dim=env.state_dim,
        action_dim=env.action_dim, n_agents=env.num_agents,
        actor_gnn_layers=config.actor_gnn_layers,
        Vl_gnn_layers=config.Vl_gnn_layers,
        Vh_gnn_layers=config.Vh_gnn_layers,
        seed=config.seed, use_rnn=not config.no_rnn,
        rnn_layers=config.rnn_layers, use_lstm=config.use_lstm,
        alpha=config.alpha, cbf_eps=config.cbf_eps,
        cbf_weight=config.cbf_weight,
    )
    algo.load(str(args.run / 'models'), args.checkpoint)
    rollout_fn = jax_jit_np(functools.partial(
        test_rollout, env, jax.jit(algo.act), algo.init_rnn_state,
        stochastic=False))

    def nearest_goal_distances(graph):
        agents = graph.type_states(type_idx=0, n_type=env.num_agents)[:, :2]
        landmarks = graph.type_states(type_idx=1, n_type=env.num_goals)[:, :2]
        goals = (env.landmark2goal(landmarks) if args.env == 'MPELine'
                 else env.landmark2goal(landmarks, env.params['comm_radius']))
        return jnp.linalg.norm(goals[:, None, :] - agents[None, :, :], axis=-1).min(axis=1)

    distance_fn = jax_jit_np(jax.vmap(nearest_goal_distances))
    keys = jr.split(jr.PRNGKey(args.seed), 1000)[:args.episodes]
    episodes = []
    for index, key in enumerate(keys):
        rollout = rollout_fn(key)
        final_distances = np.asarray(distance_fn(rollout.graph)[-1])
        costs = np.asarray(rollout.costs)
        episode = {
            'index': index,
            'reward': float(np.asarray(rollout.rewards).sum()),
            'cost': float(np.maximum(costs, 0).max(axis=(-2, -1)).sum()),
            'unsafe_agents': int((costs > 1e-6).any(axis=(0, -1)).sum()),
            'final_nearest_goal_distances': [float(x) for x in final_distances],
        }
        episodes.append(episode)
        print(f"epi {index:02d}: reward={episode['reward']:.4f} "
              f"cost={episode['cost']:.4f} unsafe_agents={episode['unsafe_agents']} "
              f"max_final_goal_distance={final_distances.max():.4f}", flush=True)

    summary = {
        'algorithm': config.algo,
        'environment': config.env,
        'training_agents': config.num_agents,
        'evaluation_agents': env.num_agents,
        'checkpoint': args.checkpoint,
        'seed': args.seed,
        'episode_count': args.episodes,
        'episode_steps': env.max_episode_steps,
        'obstacles': env.params['n_obs'],
        'area_size': env.area_size,
        'reward_mean': float(np.mean([ep['reward'] for ep in episodes])),
        'cost_mean': float(np.mean([ep['cost'] for ep in episodes])),
        'unsafe_episode_count': sum(ep['unsafe_agents'] > 0 for ep in episodes),
        'safe_agent_fraction': float(1 - np.mean([
            ep['unsafe_agents'] / env.num_agents for ep in episodes])),
        'episodes': episodes,
    }
    for threshold in (0.01, 0.03, 0.05, 0.10):
        reached = np.asarray([
            np.asarray(ep['final_nearest_goal_distances']) <= threshold
            for ep in episodes
        ])
        summary[f'final_goal_coverage_at_{threshold:.2f}'] = float(reached.mean())
        full_key = 'full_line_count' if args.env == 'MPELine' else 'full_formation_count'
        summary[f'{full_key}_at_{threshold:.2f}'] = int(reached.all(axis=1).sum())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_name(args.out.name + '.tmp')
    pending.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    pending.replace(args.out)
    print('SUMMARY', {k: v for k, v in summary.items() if k != 'episodes'}, flush=True)


if __name__ == '__main__':
    main()
