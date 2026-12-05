"""Ablation: compensated penalty with DGPPO's original task gate."""

import jax.numpy as jnp

from .compositional_local_dgppo import (
    CompositionalLocalDGPPO,
    local_compensation_terms,
)


def penalty_only_terms(values, next_values, dt, alpha, cbf_eps):
    _, penalty, current_safe, residual = local_compensation_terms(
        values, next_values, dt, alpha, cbf_eps)
    task_allowed = (residual <= 0).all(axis=-1)
    return task_allowed, penalty, current_safe


class CompositionalPenaltyDGPPO(CompositionalLocalDGPPO):
    """Isolate the local compensation penalty from its task-gate change."""

    @property
    def config(self):
        return super().config | {'composition_advantage': 'penalty_only'}

    def safety_advantage(self, values, next_values, task_advantage, step):
        task_allowed, penalty, current_safe = penalty_only_terms(
            values, next_values, self._env.dt, self.alpha, self.cbf_eps)
        weight = self.cbf_schedule_fn(step) if self.cbf_schedule else self.cbf_weight
        advantage = jnp.where(task_allowed, task_advantage,
                              jnp.zeros_like(task_advantage))
        advantage += weight * penalty.max(axis=-1)
        info = {
            'composition/initial_safe_fraction': current_safe.mean(),
            'composition/task_allowed_fraction': task_allowed.mean(),
            'composition/penalty_mean': penalty.max(axis=-1).mean(),
        }
        return -advantage, task_allowed.mean(), info
