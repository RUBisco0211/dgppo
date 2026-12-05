import numpy as np
import jax.numpy as jnp

from dgppo.algo.compositional_local_dgppo import local_compensation_terms
from dgppo.algo.compositional_penalty_dgppo import penalty_only_terms


def test_penalty_only_keeps_original_task_gate_and_compensated_penalty():
    values = jnp.array([[[[-1.0], [-1.0]]]])
    next_values = jnp.array([[[[-0.2], [-1.4]]]])
    local_gate, local_penalty, _, residual = local_compensation_terms(
        values, next_values, 0.03, 10.0, 0.01)
    gate, penalty, current_safe = penalty_only_terms(
        values, next_values, 0.03, 10.0, 0.01)

    assert bool(current_safe[0, 0])
    assert np.asarray(local_gate).all()
    np.testing.assert_array_equal(np.asarray(gate),
                                  np.asarray((residual <= 0).all(axis=-1)))
    assert not bool(gate[0, 0, 0])
    np.testing.assert_allclose(np.asarray(penalty),
                               np.asarray(local_penalty))
