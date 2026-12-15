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


def test_comp_margin_frac_interpolates_between_dgppo_and_full_compose():
    rng = np.random.default_rng(11)
    values = jnp.asarray(-rng.uniform(0.05, 2.0, size=(8, 16, 4, 2)))
    next_values = values + jnp.asarray(rng.normal(0, 0.4, size=values.shape))
    dt, alpha, eps = 0.03, 10.0, 0.01

    # theta = 0.0 matches original DGPPO (up to float32 rounding of (vp - (1-a*dt)v)/dt).
    allowed0, pen0, _, res = local_compensation_terms(
        values, next_values, dt, alpha, eps, comp_margin_frac=0.0)
    np.testing.assert_array_equal(np.asarray(allowed0), np.asarray((res <= 0).all(axis=-1)))
    np.testing.assert_allclose(np.asarray(pen0), np.asarray(jnp.maximum(res + eps, 0.0)), rtol=1e-5, atol=1e-5)

    # theta = 0.5 sits strictly between theta=0.0 and theta=1.0 while preserving Prop 1 & Prop 3.
    allowed_mid, pen_mid, _, _ = local_compensation_terms(
        values, next_values, dt, alpha, eps, comp_margin_frac=0.5)
    allowed1, pen1, _, _ = local_compensation_terms(
        values, next_values, dt, alpha, eps, comp_margin_frac=1.0)
    assert np.asarray(allowed_mid | ~allowed0).all()
    assert np.asarray(allowed1 | ~allowed_mid).all()
    assert np.asarray(pen_mid <= pen0 + 1e-5).all()
    assert np.asarray(pen1 <= pen_mid + 1e-5).all()

    # Specific check: v=-1.0, v+=-0.4 with huge supply (kappa=0.3 => (1-kappa)v=-0.7):
    # DGPPO blocks (-0.4 > -0.7), theta=0.5 allows (-0.4 <= -0.35), theta=0.3 blocks (-0.4 > -0.49).
    v = jnp.array([[[[-1.0], [-1.0]]]])
    vp = jnp.array([[[[-0.4], [-1.5]]]])
    a_03, _, _, _ = local_compensation_terms(v, vp, dt, alpha, 0.0, comp_margin_frac=0.3)
    a_05, _, _, _ = local_compensation_terms(v, vp, dt, alpha, 0.0, comp_margin_frac=0.5)
    assert not bool(a_03[0, 0, 0])
    assert bool(a_05[0, 0, 0])
