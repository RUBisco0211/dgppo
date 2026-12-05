import numpy as np
import jax.numpy as jnp

from dgppo.algo.compositional_local_dgppo import local_compensation_terms


def test_global_compensation_keeps_local_task_updates():
    values = jnp.array([[[[-1.0], [-1.0]]]])
    next_values = jnp.array([[[[-0.2], [-1.4]]]])
    allowed, penalty, current_safe, residual = local_compensation_terms(
        values, next_values, 0.03, 10.0, 0.0)
    assert bool(current_safe[0, 0])
    assert float(residual[0, 0, 0, 0]) > 0
    assert np.asarray(allowed).all()
    np.testing.assert_allclose(np.asarray(penalty), 0.0, atol=1e-6)


def test_outside_certificate_safe_set_uses_original_dgppo():
    values = jnp.array([[[[0.2], [-1.0]]]])
    next_values = jnp.array([[[[0.15], [-1.1]]]])
    allowed, penalty, current_safe, residual = local_compensation_terms(
        values, next_values, 0.03, 10.0, 0.01)
    assert not bool(current_safe[0, 0])
    np.testing.assert_array_equal(np.asarray(allowed),
                                  np.asarray((residual <= 0).all(axis=-1)))
    np.testing.assert_allclose(np.asarray(penalty),
                               np.asarray(jnp.maximum(residual + 0.01, 0)), atol=1e-6)


def test_fixed_sample_penalty_and_task_gate_never_worse_than_dgppo():
    rng = np.random.default_rng(7)
    values = jnp.asarray(-rng.uniform(0, 2, size=(8, 16, 3, 2)))
    next_values = values + jnp.asarray(rng.normal(0, 0.4, size=values.shape))
    allowed, penalty, _, residual = local_compensation_terms(
        values, next_values, 0.03, 10.0, 0.01)
    original_allowed = (residual <= 0).all(axis=-1)
    original_penalty = jnp.maximum(residual + 0.01, 0.0)
    assert np.asarray(allowed | ~original_allowed).all()
    assert np.asarray(penalty <= original_penalty + 1e-6).all()

    # With zero margin, the simultaneous zero-violation condition is exactly
    # the signed compositional CBF condition, independently for each channel.
    allowed, penalty, _, residual = local_compensation_terms(
        values, next_values, 0.03, 10.0, 0.0)
    compositional_ok = ((residual.sum(axis=-2) <= 0).all(axis=-1)
                        & (next_values <= 0).all(axis=(-2, -1)))
    np.testing.assert_array_equal(np.asarray(allowed.all(axis=-1)),
                                  np.asarray(compositional_ok))
    assert np.asarray(penalty >= 0).all()
