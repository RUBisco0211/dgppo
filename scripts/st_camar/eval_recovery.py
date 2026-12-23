"""Paired deterministic CAMAR evaluation. No evaluator observations enter training."""
import argparse
import hashlib
import json
from pathlib import Path

import jax
import numpy as np
import yaml

from dgppo.algo import make_algo
from dgppo.env import make_env


def evaluate(checkpoint, output, seed=15261, count=256, algorithm='compositional_local_dgppo', n_agents=4,
             scenario='CamarRandomGrid'):
    config = checkpoint.parent.parent/'config.yaml'
    if config.exists():
        cfg = yaml.safe_load('\n'.join(config.read_text().splitlines()[1:]))
        if cfg['env'] != scenario or cfg['algo'] != algorithm:
            raise ValueError(f'Checkpoint configuration does not match {scenario} / {algorithm}: {config}')
    env = make_env(scenario, num_agents=n_agents, num_obs=8, n_rays=32)
    algo = make_algo(algorithm, env=env, node_dim=env.node_dim,
                     edge_dim=env.edge_dim, state_dim=env.state_dim, action_dim=env.action_dim,
                     n_agents=n_agents, Vh_gnn_layers=2, actor_gnn_layers=2, Vl_gnn_layers=2,
                     use_rnn=True, rnn_layers=1, seed=1, cbf_schedule=False, cbf_weight=1.2)
    algo.load(str(checkpoint.parent), int(checkpoint.name))
    keys = jax.random.split(jax.random.PRNGKey(seed), count)
    q = algo.det_rollout_fn(algo.params, keys)
    # Use native aggregate goal flags, without defining a new distance threshold.
    states = q.next_graph.env_states.camar_state
    goals = np.asarray(states.on_goal, dtype=bool)
    assert goals.shape == (count, 128, n_agents)
    complete = goals[:, -1].all(-1)
    ever = goals.all(-1).any(-1)
    h = np.asarray(q.costs)
    collision = (h > 0).any((1, 2, 3))
    cost = np.maximum(h, 0).sum((1, 2, 3))
    reward = np.asarray(q.rewards).sum(1)
    # Agent nodes precede goal and obstacle nodes. Used only in offline evaluation.
    positions = np.asarray(q.graph.states[:, :, :n_agents, :2])
    next_positions = np.asarray(q.next_graph.states[:, :, :n_agents, :2])
    travel = np.linalg.norm(next_positions - positions, axis=-1).sum(axis=1).mean(axis=1)
    scenes = hashlib.sha256(np.asarray(q.graph.states[:, 0]).tobytes()).hexdigest()
    effort = np.linalg.norm(np.asarray(q.actions), axis=-1).mean((1, 2))
    summary = dict(environment=scenario, seed=seed, episodes=count, n_agents=n_agents,
                   agent_completion_rate=float(goals[:, -1].mean()), completion=int(complete.sum()),
                   ever_complete=int(ever.sum()), collision=int(collision.sum()),
                   safe_completion=int((complete & ~collision).sum()),
                   safe_agent_rate=float((h <= 0).all((1, 3)).mean()),
                   reward=float(reward.mean()), action_norm=float(effort.mean()),
                   mean_path=float(travel.mean()), scene_hash=scenes,
                   cost_p95=float(np.percentile(cost, 95)), cost_max=float(cost.max()))
    result = dict(checkpoint=str(checkpoint), summary=summary, completed=complete.tolist(),
                  travel=travel.tolist(), algorithm=algorithm,
                  collided=collision.tolist(), costs=cost.tolist(), returns=reward.tolist())
    output.write_text(json.dumps(result, indent=2, allow_nan=False))
    print(summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--env', default='CamarRandomGrid',
                        choices=['CamarRandomGrid', 'CamarCorridor', 'CamarCrossroads'])
    parser.add_argument('--n-agents', type=int, default=4)
    parser.add_argument('--count', type=int, default=256)
    parser.add_argument('--seed', type=int, default=15261)
    parser.add_argument('--algo', choices=['compositional_local_dgppo', 'dgppo'], required=True)
    args = parser.parse_args()
    evaluate(args.checkpoint, args.output, args.seed, args.count, args.algo, args.n_agents, args.env)
