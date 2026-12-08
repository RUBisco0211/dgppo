"""Equal-budget frozen-actor probe of safety-critic boundary supervision."""

import argparse
import functools as ft
import json
import shutil
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree_util as jtu
import numpy as np
import optax
import yaml

from dgppo.algo import make_algo
from dgppo.algo.utils import compute_dec_ocp_gae
from dgppo.env import make_env
from dgppo.trainer.data import Rollout
from dgppo.trainer.utils import compute_norm_and_clip
from scripts.eval_boundary_critic import boundary_graph


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out-run', type=Path, required=True)
    parser.add_argument('--checkpoint', default='100001')
    parser.add_argument('--mode', choices=('ordinary', 'boundary'), required=True)
    parser.add_argument('--updates', type=int, default=40)
    parser.add_argument('--batch-episodes', type=int, default=8)
    parser.add_argument('--seed', type=int, default=20261209)
    parser.add_argument('--near-width', type=float, default=0.03)
    parser.add_argument('--boundary-weight', type=float, default=0.0)
    parser.add_argument('--positive-weight', type=float, default=0.0)
    args = parser.parse_args()
    if args.updates <= 0 or args.batch_episodes <= 0 or args.near_width <= 0.001:
        parser.error('Require positive updates/batch-episodes and near-width > 0.001')
    if args.out_run.exists():
        raise FileExistsError(args.out_run)
    if args.boundary_weight < 0 or args.positive_weight < 0:
        parser.error('Sample weights must be nonnegative')

    with (args.run / 'config.yaml').open() as file:
        config = yaml.load(file, Loader=yaml.UnsafeLoader)
    if config.env != 'MPESpread' or config.num_agents != 3:
        raise ValueError('This probe currently requires 3-agent MPESpread')
    if config.obs <= 0:
        raise ValueError(f'Expected obstacles, got {config.obs}')
    env = make_env('MPESpread', num_agents=3, num_obs=config.obs)
    algo = make_algo(
        algo=config.algo, env=env, node_dim=env.node_dim, edge_dim=env.edge_dim,
        state_dim=env.state_dim, action_dim=env.action_dim, n_agents=3,
        actor_gnn_layers=config.actor_gnn_layers, Vl_gnn_layers=config.Vl_gnn_layers,
        Vh_gnn_layers=config.Vh_gnn_layers, seed=config.seed,
        use_rnn=config.use_rnn, rnn_layers=config.rnn_layers, use_lstm=config.use_lstm,
        alpha=config.alpha, cbf_eps=config.cbf_eps, cbf_weight=config.cbf_weight,
        lr_Vh=config.lr_Vh, rnn_step=config.rnn_step,
    )
    algo.load(str(args.run / 'models'), args.checkpoint)
    reset_fn = jax.jit(env.reset)

    @jax.jit
    def collect(initial_graphs):
        def one(initial_graph):
            def step(carry, _):
                graph, rnn_state = carry
                action, next_rnn = algo.act(graph, rnn_state)
                next_graph, reward, cost, done, _ = env.step(graph, action)
                return (next_graph, next_rnn), (graph, action, rnn_state,
                                                reward, cost, done, next_graph)

            _, history = jax.lax.scan(step, (initial_graph, algo.init_rnn_state), None,
                                      length=env.max_episode_steps)
            graphs, actions, states, rewards, costs, dones, next_graphs = history
            return Rollout(graphs, actions, states, rewards, costs, dones, None, next_graphs)

        return jax.vmap(one)(initial_graphs)

    @jax.jit
    def critic_targets(rollouts, vh_state):
        params = {'Vh': vh_state.params}
        values = jax.vmap(jax.vmap(ft.partial(algo.get_Vh, params=params)))(
            rollouts.graph, rollouts.rnn_states)
        final_graph = jtu.tree_map(lambda x: x[:, -1], rollouts.next_graph)
        last_rnn = rollouts.rnn_states[:, -1]
        final_rnn = jax.vmap(lambda graph, state: algo.act(graph, state)[1])(
            final_graph, last_rnn)
        final_value = jax.vmap(ft.partial(algo.get_Vh, params=params))(
            final_graph, final_rnn)
        value_sequence = jnp.concatenate([values, final_value[:, None]], axis=1)
        count = rollouts.costs.shape[0]
        horizon = rollouts.costs.shape[1]
        qh, _ = jax.vmap(ft.partial(
            compute_dec_ocp_gae, disc_gamma=algo.gamma, gae_lambda=algo.gae_lambda))(
            Tah_hs=rollouts.costs,
            T_l=jnp.zeros((count, horizon)),
            Tp1ah_Vh=value_sequence,
            Tp1_Vl=jnp.zeros((count, horizon + 1)),
        )
        return qh

    chunks = jnp.arange(env.max_episode_steps).reshape(-1, algo.rnn_step)

    @jax.jit
    def critic_update(vh_state, rollouts, targets):
        return algo.update_Vh(vh_state, rollouts, targets, rollouts.rnn_states, chunks)

    @jax.jit
    def sample_weights(rollouts, targets):
        agents = rollouts.graph.env_states.agent[..., :2]
        obstacles = rollouts.graph.env_states.obs[..., :2]
        pair_dist = jnp.linalg.norm(agents[:, :, :, None] - agents[:, :, None, :], axis=-1)
        pair_dist = jnp.where(jnp.eye(env.num_agents, dtype=bool), jnp.inf, pair_dist)
        pair_gap = pair_dist.min(axis=-1) - 2 * env.params['car_radius']
        obstacle_dist = jnp.linalg.norm(
            agents[:, :, :, None] - obstacles[:, :, None, :], axis=-1)
        obstacle_gap = obstacle_dist.min(axis=-1) - (
            env.params['car_radius'] + env.params['obs_radius'])
        gaps = jnp.stack((pair_gap, obstacle_gap), axis=-1)
        near = (gaps > 0) & (gaps <= args.near_width)
        positive = targets > 0
        return 1.0 + args.boundary_weight * near + args.positive_weight * positive

    @jax.jit
    def weighted_critic_update(vh_state, rollouts, targets, weights):
        def loss_fn(params):
            predictions = jax.vmap(jax.vmap(ft.partial(
                algo.get_Vh, params={'Vh': params})))(
                rollouts.graph, rollouts.rnn_states)
            return (optax.l2_loss(predictions, targets) * weights).sum() / weights.sum()

        loss, grads = jax.value_and_grad(loss_fn)(vh_state.params)
        grads, grad_norm = compute_norm_and_clip(grads, algo.max_grad_norm)
        return vh_state.apply_gradients(grads=grads), loss, grad_norm

    rng = np.random.default_rng(args.seed)
    key = jr.PRNGKey(args.seed)
    history = []
    for update in range(args.updates):
        key, batch_key = jr.split(key)
        episode_keys = jr.split(batch_key, args.batch_episodes)
        initial = []
        for index, episode_key in enumerate(episode_keys):
            graph = reset_fn(episode_key)
            if args.mode == 'boundary':
                channel = (update * args.batch_episodes + index) % 2
                for attempt in range(32):
                    candidate = reset_fn(jr.fold_in(episode_key, attempt))
                    try:
                        graph = boundary_graph(env, candidate, rng, channel, args.near_width)
                        break
                    except RuntimeError:
                        continue
                else:
                    raise RuntimeError(f'Could not generate training scene at update {update}')
            initial.append(graph)
        initial_graphs = jtu.tree_map(lambda *xs: jnp.stack(xs), *initial)
        rollouts = collect(initial_graphs)
        targets = critic_targets(rollouts, algo.Vh_train_state)
        weights = sample_weights(rollouts, targets)
        graph_clean = rollouts.graph._replace(env_states=None)
        next_graph_clean = rollouts.next_graph._replace(env_states=None)
        rollouts_clean = rollouts._replace(graph=graph_clean, next_graph=next_graph_clean)
        if args.boundary_weight or args.positive_weight:
            algo.Vh_train_state, loss_array, _ = weighted_critic_update(
                algo.Vh_train_state, rollouts_clean, targets, weights)
            loss = float(loss_array)
        else:
            algo.Vh_train_state, info = critic_update(
                algo.Vh_train_state, rollouts_clean, targets)
            loss = float(info['Vh/loss_Vh'])
        collision_count = int(np.asarray((rollouts.costs > 0).any(axis=(1, 2, 3))).sum())
        history.append({'update': update + 1, 'loss_Vh': loss,
                        'collision_episodes': collision_count,
                        'positive_target_fraction': float((targets > 0).mean()),
                        'weighted_fraction': float((weights > 1).mean())})
        if (update + 1) % 5 == 0 or update + 1 == args.updates:
            print(f'{args.mode} update {update + 1}/{args.updates}: '
                  f'Vh loss={loss:.5f} collisions={collision_count}/{args.batch_episodes}',
                  flush=True)

    args.out_run.mkdir(parents=True)
    shutil.copy2(args.run / 'config.yaml', args.out_run / 'config.yaml')
    algo.save(str(args.out_run / 'models'), args.updates)
    record = {
        'source_run': str(args.run), 'source_checkpoint': args.checkpoint,
        'actor_frozen': True, 'mode': args.mode, 'updates': args.updates,
        'batch_episodes': args.batch_episodes, 'seed': args.seed,
        'near_width': args.near_width, 'boundary_weight': args.boundary_weight,
        'positive_weight': args.positive_weight, 'history': history,
    }
    (args.out_run / 'probe.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'EXPERIMENT_OK mode={args.mode} run={args.out_run}', flush=True)


if __name__ == '__main__':
    main()
