from types import SimpleNamespace

import jax.numpy as jnp

from dgppo.algo.compositional_dgppo import CompositionalDGPPO
from dgppo.algo.compositional_warmup_dgppo import CompositionalWarmupDGPPO


def _algo():
    algo = CompositionalWarmupDGPPO.__new__(CompositionalWarmupDGPPO)
    algo._env = SimpleNamespace(dt=0.03)
    algo.alpha = 10.0
    algo.cbf_eps = 0.0
    algo.cbf_schedule = False
    algo.cbf_weight = 1.0
    algo.gate_warmup_steps = 20_000
    return algo


def test_infeasible_task_gate_decays_while_safety_penalty_is_unchanged():
    algo = _algo()
    values = jnp.array([[[[-1.0], [-1.0]]]])
    next_values = jnp.array([[[[0.1], [-2.0]]]])
    task = jnp.array([[[0.3, -0.4]]])
    strict, _, _ = CompositionalDGPPO.safety_advantage(
        algo, values, next_values, task, 0)

    for step, beta in [(0, 1.0), (10_000, 0.5), (20_000, 0.0), (30_000, 0.0)]:
        actual, _, info = algo.safety_advantage(values, next_values, task, step)
        assert bool(jnp.allclose(actual, strict - beta * task))
        assert bool(jnp.allclose(info['composition/gate_warmup_beta'], beta))


def test_feasible_task_advantage_is_not_scaled():
    algo = _algo()
    values = jnp.array([[[[-1.0], [-1.0]]]])
    next_values = jnp.array([[[[-0.2], [-1.4]]]])
    task = jnp.array([[[0.3, -0.4]]])
    strict, _, _ = CompositionalDGPPO.safety_advantage(
        algo, values, next_values, task, 0)
    for step in [0, 10_000, 20_000]:
        actual, _, info = algo.safety_advantage(values, next_values, task, step)
        assert bool(jnp.array_equal(actual, strict))
        assert float(info['composition/task_advantage_multiplier_mean']) == 1.0
