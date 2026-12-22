"""Paired MPESpread zero-shot evaluation at a different agent count."""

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
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--num-agents', type=int, default=5)
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--match-test-scenes', action='store_true',
                        help='Use the same episode keys as test.py')
    args = parser.parse_args()
    if not 1 <= args.episodes <= 1000:
        raise ValueError('episodes must be between 1 and 1000')

    with (args.run / 'config.yaml').open() as file:
        config = yaml.load(file, Loader=yaml.UnsafeLoader)
    if config.env != 'MPESpread':
        raise ValueError('This evaluator is only for MPESpread')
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
    model_dir = args.run / 'models'
    if args.checkpoint is None:
        names = [path.name for path in model_dir.iterdir() if path.is_dir()]
        checkpoint = 'latest' if 'latest' in names else str(max(int(n) for n in names if n.isdigit()))
    else:
        checkpoint = args.checkpoint
    algo.load(str(model_dir), checkpoint)

    rollout_fn = jax_jit_np(functools.partial(
        test_rollout, env, jax.jit(algo.act), algo.init_rnn_state,
        stochastic=False))

    def goal_distance(graph):
        agents = graph.type_states(type_idx=0, n_type=env.num_agents)[:, :2]
        goals = graph.type_states(type_idx=1, n_type=env.num_goals)[:, :2]
        return jnp.linalg.norm(goals[:, None, :] - agents[None, :, :], axis=-1).min(axis=1)

    goal_distance_fn = jax_jit_np(jax.vmap(goal_distance))
    keys = jr.split(jr.PRNGKey(args.seed), 1000)[:args.episodes]
    episodes = []
    for index, key in enumerate(keys):
        # Keep the existing reach probe's keys unless matching test.py scenes.
        initial_key = key if args.match_test_scenes else jr.split(key)[0]
        rollout = rollout_fn(initial_key)
        distances = np.asarray(goal_distance_fn(rollout.graph))
        min_goal_distances = distances.min(axis=0)
        costs = np.asarray(rollout.costs)
        positive_cost = np.maximum(costs, 0)
        episode = {
            'index': index,
            'reward': float(np.asarray(rollout.rewards).sum()),
            'cost': float(positive_cost.max(axis=(-2, -1)).sum()),
            'unsafe_agents': int((costs > 1e-6).any(axis=(0, -1)).sum()),
            'min_goal_distances': [float(x) for x in min_goal_distances],
        }
        episodes.append(episode)
        print(f"epi {index:02d}: reward={episode['reward']:.4f} "
              f"cost={episode['cost']:.4f} unsafe_agents={episode['unsafe_agents']} "
              f"max_goal_min_dist={max(episode['min_goal_distances']):.4f}", flush=True)

    summary = {
        'algorithm': config.algo,
        'environment': config.env,
        'training_seed': config.seed,
        'recovery_horizon': getattr(config, 'recovery_horizon', 0),
        'comp_margin_frac': getattr(config, 'comp_margin_frac', 1.0),
        'match_test_scenes': args.match_test_scenes,
        'training_agents': config.num_agents,
        'evaluation_agents': args.num_agents,
        'checkpoint': checkpoint,
        'seed': args.seed,
        'episode_count': args.episodes,
        'episode_steps': env.max_episode_steps,
        'obstacles': env.params['n_obs'],
        'area_size': env.area_size,
        'reward_mean': float(np.mean([ep['reward'] for ep in episodes])),
        'cost_mean': float(np.mean([ep['cost'] for ep in episodes])),
        'unsafe_episode_count': sum(ep['unsafe_agents'] > 0 for ep in episodes),
        'safe_agent_fraction': float(1 - np.mean([ep['unsafe_agents'] / args.num_agents for ep in episodes])),
        'episodes': episodes,
    }
    for threshold in (0.01, 0.03, 0.05, 0.10):
        reached = np.asarray([
            np.asarray(ep['min_goal_distances']) <= threshold for ep in episodes
        ])
        summary[f'reach_fraction_at_{threshold:.2f}'] = float(reached.mean())
        summary[f'full_reach_count_at_{threshold:.2f}'] = int(reached.all(axis=1).sum())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_name(args.out.name + '.tmp')
    pending.write_text(json.dumps(summary, indent=2, sort_keys=True) + '\n')
    pending.replace(args.out)
    print('SUMMARY', {key: value for key, value in summary.items() if key != 'episodes'}, flush=True)


if __name__ == '__main__':
    main()
