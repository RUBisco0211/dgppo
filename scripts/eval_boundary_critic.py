"""Probe a trained MPESpread safety critic on ordinary and near-collision scenes."""

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import yaml

from dgppo.algo import make_algo
from dgppo.env import make_env


def geometric_gaps(agent, obs, agent_radius, obs_radius):
    """Signed clearance for each agent and the two MPE safety channels."""
    positions = np.asarray(agent)[..., :2]
    pair_dist = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
    np.fill_diagonal(pair_dist, np.inf)
    pair_gap = pair_dist.min(axis=1) - 2 * agent_radius
    if len(obs):
        obs_dist = np.linalg.norm(positions[:, None] - np.asarray(obs)[None, :, :2], axis=-1)
        obs_gap = obs_dist.min(axis=1) - agent_radius - obs_radius
    else:
        obs_gap = np.full(len(agent), np.inf)
    return np.stack([pair_gap, obs_gap], axis=-1)


def boundary_graph(env, base_graph, rng, channel, near_width):
    """Move one agent just outside a collision surface, retaining a feasible joint scene."""
    state = base_graph.env_states
    original = np.asarray(state.agent)
    obstacles = np.asarray(state.obs)
    agent_radius = env.params['car_radius']
    obs_radius = env.params['obs_radius']
    if channel == 1 and len(obstacles) == 0:
        raise ValueError('Obstacle boundary requested without obstacles')
    for _ in range(128):
        agents = original.copy()
        angle = rng.uniform(0, 2 * np.pi)
        direction = np.array([np.cos(angle), np.sin(angle)])
        clearance = rng.uniform(0.001, near_width)
        if channel == 0:
            moved = 1
            agents[1, :2] = agents[0, :2] + (2 * agent_radius + clearance) * direction
        else:
            moved = 0
            agents[0, :2] = obstacles[0, :2] + (agent_radius + obs_radius + clearance) * direction
        if np.any(agents[moved, :2] < 0) or np.any(agents[moved, :2] > env.area_size):
            continue
        gaps = geometric_gaps(agents, obstacles, agent_radius, obs_radius)
        if np.all(gaps > 0):
            new_state = state._replace(agent=jnp.asarray(agents))
            return env.get_graph(new_state)
    raise RuntimeError('Could not generate a collision-free near-boundary scene')


def finite_horizon_targets(costs, final_cost, gamma):
    """Original max/discount recursion, evaluated from observed full trajectories."""
    targets = np.empty_like(costs)
    next_value = np.asarray(final_cost)
    for step in range(len(costs) - 1, -1, -1):
        current = costs[step]
        continuation = (1 - gamma) * current.max(axis=-1, keepdims=True) + gamma * next_value
        next_value = np.maximum(current, continuation)
        targets[step] = next_value
    return targets


def summarize(values, targets, gaps, near_width, dt, alpha):
    near = (gaps > 0) & (gaps <= near_width)
    positive = targets > 0
    missed = positive & (values <= 0)
    residual_pred = values[1:] - (1 - alpha * dt) * values[:-1]
    residual_target = targets[1:] - (1 - alpha * dt) * targets[:-1]
    allowed_pred = (
        (values[:-1] <= 0).all(axis=(1, 2))
        & (values[1:] <= 0).all(axis=(1, 2))
        & (residual_pred.sum(axis=1) <= 0).all(axis=1)
    )
    allowed_target = (
        (targets[:-1] <= 0).all(axis=(1, 2))
        & (targets[1:] <= 0).all(axis=(1, 2))
        & (residual_target.sum(axis=1) <= 0).all(axis=1)
    )
    return {
        'samples': int(values.size),
        'near_samples': int(near.sum()),
        'positive_targets': int(positive.sum()),
        'missed_positive_targets': int(missed.sum()),
        'near_positive_targets': int((near & positive).sum()),
        'near_missed_positive_targets': int((near & missed).sum()),
        'absolute_error_sum': float(np.abs(values - targets).sum()),
        'near_absolute_error_sum': float((np.abs(values - targets) * near).sum()),
        'predicted_compensation_allowed': int(allowed_pred.sum()),
        'predicted_allowed_target_disallowed': int((allowed_pred & ~allowed_target).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--ordinary-episodes', type=int, default=64)
    parser.add_argument('--boundary-episodes', type=int, default=64)
    parser.add_argument('--seed', type=int, default=20261208)
    parser.add_argument('--near-width', type=float, default=0.03)
    args = parser.parse_args()
    if args.ordinary_episodes < 0 or args.boundary_episodes < 0 or args.near_width <= 0.001:
        parser.error('Episode counts must be nonnegative and near-width must exceed 0.001')
    if args.ordinary_episodes + args.boundary_episodes == 0:
        parser.error('At least one episode is required')

    with (args.run / 'config.yaml').open() as file:
        config = yaml.load(file, Loader=yaml.UnsafeLoader)
    if config.env != 'MPESpread' or config.num_agents != 3:
        raise ValueError('This diagnostic currently requires 3-agent MPESpread')
    env = make_env('MPESpread', num_agents=3, num_obs=config.obs)
    algo = make_algo(
        algo=config.algo, env=env, node_dim=env.node_dim, edge_dim=env.edge_dim,
        state_dim=env.state_dim, action_dim=env.action_dim, n_agents=3,
        actor_gnn_layers=config.actor_gnn_layers, Vl_gnn_layers=config.Vl_gnn_layers,
        Vh_gnn_layers=config.Vh_gnn_layers, seed=config.seed,
        use_rnn=config.use_rnn, rnn_layers=config.rnn_layers, use_lstm=config.use_lstm,
        alpha=config.alpha, cbf_eps=config.cbf_eps, cbf_weight=config.cbf_weight,
    )
    model_dir = args.run / 'models'
    if args.checkpoint is None:
        checkpoint = 'latest' if (model_dir / 'latest').is_dir() else str(max(
            int(path.name) for path in model_dir.iterdir() if path.is_dir() and path.name.isdigit()))
    else:
        checkpoint = args.checkpoint
    algo.load(str(model_dir), checkpoint)

    @jax.jit
    def rollout(initial_graph):
        def step(carry, _):
            graph, rnn_state = carry
            action, next_rnn = algo.act(graph, rnn_state)
            next_graph, _, cost, _, _ = env.step(graph, action)
            return (next_graph, next_rnn), (graph, rnn_state, cost, next_graph)

        _, history = jax.lax.scan(step, (initial_graph, algo.init_rnn_state), None,
                                  length=env.max_episode_steps)
        return history

    value_fn = jax.jit(jax.vmap(algo.get_Vh))
    reset_fn = jax.jit(env.reset)
    keys = jr.split(jr.PRNGKey(args.seed), args.ordinary_episodes + args.boundary_episodes)
    rng = np.random.default_rng(args.seed)
    totals = {kind: {} for kind in ('ordinary', 'boundary')}
    episodes = []
    for index, key in enumerate(keys):
        kind = 'ordinary' if index < args.ordinary_episodes else 'boundary'
        initial_graph = reset_fn(key)
        if kind == 'boundary':
            channel = (index - args.ordinary_episodes) % 2
            for reset_attempt in range(32):
                candidate = reset_fn(jr.fold_in(key, reset_attempt))
                try:
                    initial_graph = boundary_graph(env, candidate, rng, channel, args.near_width)
                    break
                except RuntimeError:
                    continue
            else:
                raise RuntimeError(f'Could not generate boundary scene for episode {index}')
        graphs, rnn_states, costs, next_graphs = rollout(initial_graph)
        values = np.asarray(value_fn(graphs, rnn_states))
        costs = np.asarray(costs)
        final_graph = jtu.tree_map(lambda array: array[-1], next_graphs)
        targets = finite_horizon_targets(costs, np.asarray(env.get_cost(final_graph)), algo.gamma)
        states = np.asarray(graphs.env_states.agent)
        obstacles = np.asarray(graphs.env_states.obs)
        gaps = np.stack([
            geometric_gaps(states[t], obstacles[t], env.params['car_radius'], env.params['obs_radius'])
            for t in range(env.max_episode_steps)
        ])
        metrics = summarize(values, targets, gaps, args.near_width, env.dt, algo.alpha)
        metrics['index'] = index
        metrics['kind'] = kind
        metrics['collision'] = bool((costs > 0).any())
        episodes.append(metrics)
        aggregate = totals[kind]
        for name, value in metrics.items():
            if name not in ('index', 'kind'):
                aggregate[name] = aggregate.get(name, 0) + value
        if (index + 1) % 8 == 0 or index + 1 == len(keys):
            print(f'processed {index + 1}/{len(keys)}; latest={kind}; '
                  f'near={metrics["near_samples"]}; miss={metrics["near_missed_positive_targets"]}',
                  flush=True)

    for aggregate in totals.values():
        if aggregate.get('samples'):
            aggregate['miss_rate_given_positive'] = (
                aggregate['missed_positive_targets'] / aggregate['positive_targets']
                if aggregate['positive_targets'] else None)
            aggregate['near_miss_rate_given_positive'] = (
                aggregate['near_missed_positive_targets'] / aggregate['near_positive_targets']
                if aggregate['near_positive_targets'] else None)
            aggregate['mean_absolute_error'] = aggregate['absolute_error_sum'] / aggregate['samples']
            aggregate['near_mean_absolute_error'] = (
                aggregate['near_absolute_error_sum'] / aggregate['near_samples']
                if aggregate['near_samples'] else None)
    result = {
        'run': str(args.run), 'checkpoint': checkpoint, 'seed': args.seed,
        'ordinary_episodes': args.ordinary_episodes, 'boundary_episodes': args.boundary_episodes,
        'near_width': args.near_width, 'summary': totals, 'episodes': episodes,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_name(args.out.name + '.tmp')
    pending.write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    pending.replace(args.out)
    print('SUMMARY', json.dumps(totals, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
