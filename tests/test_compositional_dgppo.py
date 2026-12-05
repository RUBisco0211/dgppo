from types import SimpleNamespace

import jax.numpy as jnp

from dgppo.algo.compositional_dgppo import CompositionalDGPPO, compositional_terms


def test_compensation_keeps_task_advantage_and_uses_shared_margin():
    algo = CompositionalDGPPO.__new__(CompositionalDGPPO)
    algo._env = SimpleNamespace(dt=0.03)
    algo.alpha = 10.0
    algo.cbf_eps = 0.0
    algo.cbf_schedule = False
    algo.cbf_weight = 1.0
    values = jnp.array([[[[-1.0], [-1.0]]]])
    next_values = jnp.array([[[[-0.2], [-1.4]]]])
    task = jnp.array([[[0.3, -0.4]]])
    actual, safe_data, info = algo.safety_advantage(values, next_values, task, 0)
    assert jnp.array_equal(actual, -task)
    assert float(safe_data) == 1.0
    assert float(info['composition/compensable_given_initial_safe']) == 1.0


def test_unsafe_agent_gives_identical_joint_penalty_to_every_agent():
    algo = CompositionalDGPPO.__new__(CompositionalDGPPO)
    algo._env = SimpleNamespace(dt=0.03)
    algo.alpha = 10.0
    algo.cbf_eps = 0.0
    algo.cbf_schedule = False
    algo.cbf_weight = 1.0
    values = jnp.array([[[[-1.0], [-1.0]]]])
    next_values = jnp.array([[[[0.1], [-2.0]]]])
    actual, safe_data, _ = algo.safety_advantage(values, next_values,
                                                   jnp.array([[[0.3, -0.4]]]), 0)
    assert float(safe_data) == 0.0
    assert jnp.array_equal(actual[0, 0, 0], actual[0, 0, 1])
    assert float(actual[0, 0, 0]) < 0


def test_cost_channels_cannot_compensate_each_other():
    values = jnp.full((1, 1, 2, 2), -1.0)
    next_values = jnp.array([[[[-0.2, -0.2], [-1.4, -0.2]]]])
    feasible, penalty, _, global_ok, local_ok = compositional_terms(
        values, next_values, 0.03, 10.0, 0.0)
    assert not bool(feasible[0, 0])
    assert not bool(global_ok[0, 0])
    assert bool(local_ok[0, 0])
    assert float(penalty[0, 0]) > 0


def test_cbf_eps_does_not_change_exact_feasibility():
    values = jnp.array([[[[-1.0], [-1.0]]]])
    # Keep the residual slightly negative: -0.7 rounds above the exact
    # boundary in float32 and makes feasibility depend on roundoff.
    next_values = jnp.array([[[[-0.7001], [-0.7001]]]])
    feasible, penalty, _, _, _ = compositional_terms(
        values, next_values, 0.03, 10.0, 0.01)
    assert bool(feasible[0, 0])
    assert float(penalty[0, 0]) > 0
