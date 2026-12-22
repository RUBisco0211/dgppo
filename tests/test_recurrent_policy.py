"""Consistency of the first PPO replay with the sampling policy."""
import unittest

import jax
import jax.numpy as jnp
import jax.random as jr

from dgppo.algo import make_algo
from dgppo.env import make_env


class RecurrentPolicyTest(unittest.TestCase):
    def test_unchanged_actor_reproduces_action_probabilities_across_chunks(self):
        env = make_env("MPESpread", num_agents=3, num_obs=3, max_step=48)
        algo = make_algo(
            "compositional_local_dgppo", env=env, node_dim=env.node_dim,
            edge_dim=env.edge_dim, state_dim=env.state_dim, action_dim=env.action_dim,
            n_agents=env.num_agents, use_rnn=True, rnn_step=16, recovery_horizon=8, seed=2,
        )
        rollout = algo.collect(algo.params, jr.split(jr.PRNGKey(1), 2))
        chunks = jnp.arange(env.max_episode_steps).reshape(-1, algo.rnn_step)
        _, metrics = jax.jit(algo.update_policy)(
            algo.policy_train_state, rollout, jnp.ones_like(rollout.log_pis), chunks
        )

        # Before any parameter change, every action's importance ratio should be one.
        self.assertLess(float(metrics["policy/total_variation_dist"]), 1e-6)
        self.assertEqual(float(metrics["policy/clip_frac"]), 0.0)
