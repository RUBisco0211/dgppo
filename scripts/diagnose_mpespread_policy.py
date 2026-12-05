"""Inspect task progress and safety-advantage terms on paired MPESpread rollouts."""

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
from dgppo.algo.compositional_dgppo import compositional_terms
from dgppo.env import make_env
from dgppo.trainer.utils import test_rollout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--stochastic', action='store_true')
    args = parser.parse_args()

    with (args.run / 'config.yaml').open() as file:
        config = yaml.load(file, Loader=yaml.UnsafeLoader)
    if config.env != 'MPESpread' or config.algo not in ('dgppo', 'compositional_dgppo'):
        raise ValueError('Expected an MPESpread DGPPO or compositional_dgppo run')
    env = make_env('MPESpread', num_agents=config.num_agents, num_obs=config.obs)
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
    if args.stochastic:
        def sampled_actor(graph, rnn_state, key):
            action, _, next_rnn_state = algo.step(graph, rnn_state, key)
            return action, next_rnn_state

        actor = jax.jit(sampled_actor)
    else:
        actor = jax.jit(algo.act)
    rollout_fn = jax.jit(functools.partial(
        test_rollout, env, actor, algo.init_rnn_state,
        stochastic=args.stochastic))

    def goal_distances(graph):
        agents = graph.type_states(type_idx=0, n_type=env.num_agents)[:, :2]
        goals = graph.type_states(type_idx=1, n_type=env.num_goals)[:, :2]
        return jnp.linalg.norm(goals[:, None] - agents[None, :], axis=-1).min(axis=1)

    def analyze(rollout):
        values = jax.vmap(algo.get_Vh)(rollout.graph, rollout.rnn_states)
        next_rnn_states = jax.vmap(lambda g, s: algo.act(g, s)[1])(
            rollout.graph, rollout.rnn_states)
        next_values = jax.vmap(algo.get_Vh)(rollout.next_graph, next_rnn_states)
        if config.algo == 'dgppo':
            residual = (next_values - values) / env.dt + config.alpha * values
            feasible = (residual <= 0).all(axis=-1)
            penalty = jnp.maximum(residual + config.cbf_eps, 0).max(axis=-1)
        else:
            feasible, penalty, _, _, _ = compositional_terms(
                values, next_values, env.dt, config.alpha, config.cbf_eps)
        positive_on_feasible = (feasible & (penalty > 0)).sum()
        feasible_count = feasible.sum()
        infeasible_count = feasible.size - feasible_count

        distances = jax.vmap(goal_distances)(rollout.graph)
        next_distances = jax.vmap(goal_distances)(rollout.next_graph)
        positions = jax.vmap(lambda g: g.type_states(0, env.num_agents)[:, :2])(rollout.graph)
        next_positions = jax.vmap(lambda g: g.type_states(0, env.num_agents)[:, :2])(rollout.next_graph)
        path_length = jnp.linalg.norm(next_positions - positions, axis=-1).sum(axis=0).mean()
        return {
            'reward': rollout.rewards.sum(),
            'cost': jnp.maximum(rollout.costs, 0).max(axis=(-2, -1)).sum(),
            'initial_goal_distance': distances[0].mean(),
            'final_goal_distance': next_distances[-1].mean(),
            'min_goal_distance': jnp.minimum(distances.min(axis=0), next_distances[-1]).mean(),
            'reached_goal_fraction_0.05': (distances.min(axis=0) <= 0.05).mean(),
            'path_length_per_agent': path_length,
            'action_norm_mean': jnp.linalg.norm(rollout.actions, axis=-1).mean(),
            'feasible_count': feasible_count,
            'infeasible_count': infeasible_count,
            'positive_penalty_on_feasible_count': positive_on_feasible,
            'positive_penalty_count': (penalty > 0).sum(),
            'penalty_sum': penalty.sum(),
            'penalty_sum_feasible': jnp.where(feasible, penalty, 0).sum(),
            'penalty_sum_infeasible': jnp.where(~feasible, penalty, 0).sum(),
        }

    analyze_fn = jax.jit(analyze)
    keys = jr.split(jr.PRNGKey(args.seed), 1000)[:args.episodes]
    episodes = []
    for index, key in enumerate(keys):
        initial_key, _ = jr.split(key)
        episode = {k: float(np.asarray(v)) for k, v in
                   analyze_fn(rollout_fn(initial_key)).items()}
        episode['index'] = index
        episodes.append(episode)
        print(f"epi {index:02d}: reward={episode['reward']:.4f} "
              f"cost={episode['cost']:.4f} "
              f"final_goal_distance={episode['final_goal_distance']:.4f}", flush=True)

    counts = {k: sum(ep[k] for ep in episodes) for k in (
        'feasible_count', 'infeasible_count', 'positive_penalty_on_feasible_count',
        'positive_penalty_count', 'penalty_sum', 'penalty_sum_feasible',
        'penalty_sum_infeasible')}
    summary = {
        'algorithm': config.algo,
        'episodes': args.episodes,
        'seed': args.seed,
        'checkpoint': args.checkpoint,
        'stochastic': args.stochastic,
        'mean_reward': float(np.mean([ep['reward'] for ep in episodes])),
        'mean_initial_goal_distance': float(np.mean([ep['initial_goal_distance'] for ep in episodes])),
        'mean_final_goal_distance': float(np.mean([ep['final_goal_distance'] for ep in episodes])),
        'mean_min_goal_distance': float(np.mean([ep['min_goal_distance'] for ep in episodes])),
        'mean_reached_goal_fraction_0.05': float(np.mean([ep['reached_goal_fraction_0.05'] for ep in episodes])),
        'mean_path_length_per_agent': float(np.mean([ep['path_length_per_agent'] for ep in episodes])),
        'mean_action_norm': float(np.mean([ep['action_norm_mean'] for ep in episodes])),
        'feasible_fraction': counts['feasible_count'] / (counts['feasible_count'] + counts['infeasible_count']),
        'positive_penalty_fraction': counts['positive_penalty_count'] / (counts['feasible_count'] + counts['infeasible_count']),
        'positive_penalty_given_feasible': counts['positive_penalty_on_feasible_count'] / max(counts['feasible_count'], 1),
        'mean_penalty': counts['penalty_sum'] / (counts['feasible_count'] + counts['infeasible_count']),
        'mean_penalty_given_feasible': counts['penalty_sum_feasible'] / max(counts['feasible_count'], 1),
        'mean_penalty_given_infeasible': counts['penalty_sum_infeasible'] / max(counts['infeasible_count'], 1),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({'summary': summary, 'episodes': episodes}, indent=2) + '\n')
    print('SUMMARY', summary, flush=True)


if __name__ == '__main__':
    main()
