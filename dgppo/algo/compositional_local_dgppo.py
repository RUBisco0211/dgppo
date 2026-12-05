"""Per-agent compensated safety advantage for signed DGPPO critics."""

import jax.numpy as jnp

from .compose_dgppo import ComposeDGPPO


def local_compensation_terms(values, next_values, dt, alpha, cbf_eps):
    """Return per-agent feasibility and penalty for [batch, time, agent, cost]."""
    residual = (next_values - values) / dt + alpha * values
    positive = jnp.maximum(residual, 0.0)
    negative = jnp.maximum(-residual, 0.0)
    demand = positive.sum(axis=-2, keepdims=True)
    supply = negative.sum(axis=-2, keepdims=True)
    ratio = jnp.minimum(supply / jnp.where(demand > 0, demand, 1.0), 1.0)
    compensated = (1.0 - ratio) * positive

    # A signed certificate needs this local next-state condition as well as
    # the aggregate residual condition. Outside the certificate-safe set,
    # recover with DGPPO's original residual instead of demanding one-step safety.
    next_violation = jnp.maximum(next_values / dt, 0.0)
    current_safe = (values <= 0).all(axis=(-2, -1), keepdims=True)
    raw_violation = jnp.where(
        current_safe, jnp.maximum(compensated, next_violation), positive)
    task_allowed = (raw_violation <= 0).all(axis=-1)

    original_penalty = jnp.maximum(residual + cbf_eps, 0.0)
    # The original epsilon margin may give positive penalty even for a zero
    # raw violation. Cap the compensated margin by the original per-element
    # margin to preserve the fixed-sample non-increase property.
    compensated_penalty = jnp.minimum(
        jnp.maximum(raw_violation + cbf_eps, 0.0), original_penalty)
    penalty = jnp.where(current_safe, compensated_penalty, original_penalty)
    return task_allowed, penalty, current_safe.squeeze((-2, -1)), residual


class CompositionalLocalDGPPO(ComposeDGPPO):
    """Use global residual compensation with local actor credit assignment."""

    @property
    def config(self):
        return super().config | {'composition_advantage': 'local_compensated'}

    def safety_advantage(self, values, next_values, task_advantage, step):
        task_allowed, penalty, current_safe, residual = local_compensation_terms(
            values, next_values, self._env.dt, self.alpha, self.cbf_eps)
        weight = self.cbf_schedule_fn(step) if self.cbf_schedule else self.cbf_weight
        advantage = jnp.where(task_allowed, task_advantage,
                              jnp.zeros_like(task_advantage))
        advantage += weight * penalty.max(axis=-1)
        info = {
            'composition/initial_safe_fraction': current_safe.mean(),
            'composition/task_allowed_fraction': task_allowed.mean(),
            'composition/penalty_mean': penalty.max(axis=-1).mean(),
            'composition/compensated_task_fraction': (
                task_allowed & (residual > 0).any(axis=-1)).mean(),
        }
        return -advantage, task_allowed.mean(), info
