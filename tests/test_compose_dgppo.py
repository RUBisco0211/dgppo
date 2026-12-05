import jax.numpy as jnp
from types import SimpleNamespace

from dgppo.algo.compose_dgppo import composition_terms
from dgppo.algo.dgppo import DGPPO


def _terms(next_values):
    values = jnp.array([[[[-1.0], [-1.0]]]])
    return composition_terms(values, jnp.asarray(next_values).reshape(1, 1, 2, 1),
                             dt=0.03, alpha=10.0, cbf_eps=0.0)


def test_compensation_accepts_local_residual_increase():
    feasible, penalty, residual, compensated = _terms([-0.2, -1.4])
    assert bool(feasible[0, 0])
    assert float(residual[0, 0, 0, 0]) > 0
    assert bool(compensated[0, 0, 0])
    assert jnp.all(penalty == 0)


def test_next_unsafe_cannot_be_hidden_by_global_sum():
    feasible, penalty, _, _ = _terms([0.1, -2.0])
    assert not bool(feasible[0, 0])
    assert float(penalty[0, 0, 0]) > 0


def test_safe_next_states_still_need_nonpositive_residual_sum():
    feasible, penalty, _, _ = _terms([-0.2, -0.2])
    assert not bool(feasible[0, 0])
    assert jnp.all(penalty > 0)


def test_cost_channels_do_not_compensate_each_other():
    values = jnp.full((1, 1, 2, 2), -1.0)
    next_values = jnp.array([[[[-0.2, -0.2], [-1.4, -0.2]]]])
    feasible, _, _, _ = composition_terms(values, next_values, 0.03, 10.0, 0.0)
    assert not bool(feasible[0, 0])


def test_original_dgppo_safety_formula_is_preserved():
    algo = DGPPO.__new__(DGPPO)
    algo._env = SimpleNamespace(dt=0.03)
    algo.alpha = 10.0
    algo.cbf_eps = 0.01
    algo.cbf_schedule = False
    algo.cbf_weight = 1.0
    values = jnp.array([[[[-1.0], [-1.0]]]])
    next_values = jnp.array([[[[-0.2], [-1.4]]]])
    task = jnp.array([[[0.5, 0.5]]])
    derivative = (next_values - values) / 0.03 + 10.0 * values
    safe = (derivative <= 0).min(axis=-1)
    expected = -(jnp.where(safe, task, jnp.zeros_like(task))
                 + jnp.maximum(derivative + 0.01, 0).max(axis=-1))
    actual, _, _ = algo.safety_advantage(values, next_values, task, 0)
    assert jnp.array_equal(actual, expected)
