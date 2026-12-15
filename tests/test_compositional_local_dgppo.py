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


def test_recovery_separates_identical_borrowing_transitions():
    # Both borrowers take -1 -> -0.4. Only an uninterrupted return to -0.7 counts.
    roll = jnp.asarray([[[-1., -1.], [-.4, -1.5], [x, -1.5], [y, -1.5], [-1., -1.5]]
                        for x, y in [(-.5, -.8), (.1, -.8), (-.5, -.6)]])[..., None]
    gate, penalty, _, _ = local_compensation_terms(roll[:, :-1], roll[:, 1:], .03, 10., 0.,
                                                   recovery_horizon=2)
    np.testing.assert_array_equal(gate[:, 0, 0], [True, False, False])
    np.testing.assert_allclose(penalty[:, 0, 0, 0], [0., 10., 1./.3], atol=2e-6)


def test_recovery_preserves_bounds_and_truncation():
    rng = np.random.default_rng(14)
    v = jnp.asarray(-rng.uniform(.01, 1., size=(20, 18, 4, 2)))
    v = v.at[0, 0, 1, 1].set(.2)
    args = (v[:, :-1], v[:, 1:], .03, 10., .01)
    old, p0, safe, r = local_compensation_terms(*args)
    new, p1, _, _ = local_compensation_terms(*args, recovery_horizon=4)
    assert (old | ~new).all() and (new | (r > 0).any(-1)).all()
    assert (p0 <= p1).all() and (p1 <= jnp.maximum(r + .01, 0.)).all()
    assert (old & ~new).any()
    np.testing.assert_array_equal(p0[:, -5:], p1[:, -5:])
    np.testing.assert_array_equal(p0[~safe], p1[~safe])


def test_joint_intersection_and_penalty_on_common_samples():
    rng = np.random.default_rng(15261)
    v = -rng.uniform(.01, 1, (12, 40, 4, 2)).astype(np.float32)
    v[0, 5, 0, 0] = .2
    v[1, 8, 1, 0] = 0.
    args = (jnp.array(v[:, :-1]), jnp.array(v[:, 1:]), .03, 10., .01)
    theta, pt, *_ = local_compensation_terms(*args, .7, 0)
    recovery, pr, *_ = local_compensation_terms(*args, 1., 8)
    joint, pj, *_ = local_compensation_terms(*args, .7, 8)
    np.testing.assert_array_equal(joint, theta & recovery)
    np.testing.assert_allclose(pj, jnp.maximum(pt, pr), atol=1e-6)
    assert (theta & ~recovery).any() and (recovery & ~theta).any()


def test_recovery_prefix_reference_and_last_valid_step():
    from dgppo.algo.compositional_local_dgppo import recovery_gap
    rng = np.random.default_rng(5)
    x = rng.uniform(-1, .1, (3, 18, 4, 2)).astype(np.float32)
    x[0, 7:17, 1, 1] = [-1.] + [-.25] * 8 + [-.8]
    got = recovery_gap(jnp.array(x[:, :-1]), jnp.array(x[:, 1:]), .03, 10., 8)
    ref = np.zeros_like(got)
    for i, t, j, k in np.ndindex(ref.shape):
        if t + 9 >= ref.shape[1]:
            continue
        window = x[i, t+1:t+10, j, k]
        prefix = []
        for value in window:
            if value > 0:
                break
            prefix.append(value)
        if prefix:
            ref[i, t, j, k] = max(0, min(prefix) - .7 * x[i, t, j, k]) / .03
    np.testing.assert_allclose(got, ref, atol=4e-6)
    assert got[0, 7, 1, 1] == 0 and np.all(got[:, 8:] == 0)
