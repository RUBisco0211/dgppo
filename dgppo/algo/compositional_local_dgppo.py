"""Per-agent compensated safety advantage for signed DGPPO critics."""

import jax.numpy as jnp

from .compose_dgppo import ComposeDGPPO


def recovery_gap(values, next_values, dt, alpha, horizon):
    """Unrecovered residual rate from a sampled trajectory, never an action filter.

    Each [batch, agent, channel] uses its own prefix up to the first positive
    certificate. Drop incomplete windows, including the bootstrapped endpoint.
    """
    best = next_values
    safe = next_values <= 0
    for k in range(1, horizon + 1):
        future = jnp.roll(next_values, -k, axis=1)
        safe = safe & (future <= 0)
        best = jnp.where(safe, jnp.minimum(best, future), best)
    valid = jnp.arange(values.shape[1]) + horizon + 1 < values.shape[1]
    gap = jnp.maximum(best - (1.0 - alpha * dt) * values, 0.0) / dt
    return jnp.where(valid[None, :, None, None] & (next_values <= 0), gap, 0.0)


def local_compensation_terms(values, next_values, dt, alpha, cbf_eps, comp_margin_frac=1.0,
                             recovery_horizon=0):
    """Return per-agent feasibility and penalty for [batch, time, agent, cost]."""
    residual = (next_values - values) / dt + alpha * values
    positive = jnp.maximum(residual, 0.0)
    negative = jnp.maximum(-residual, 0.0)
    demand = positive.sum(axis=-2, keepdims=True)
    supply = negative.sum(axis=-2, keepdims=True)
    ratio = jnp.minimum(supply / jnp.where(demand > 0, demand, 1.0), 1.0)
    compensated = (1.0 - ratio) * positive

    # A signed certificate needs this local next-state condition as well as
    # the aggregate residual condition. With comp_margin_frac = theta in [0, 1],
    # beta_i <= -theta * (1 - alpha * dt) * v_i, i.e. v_i^+ <= (1 - theta)(1 - alpha * dt) v_i.
    # theta=1 recovers v_i^+ <= 0; theta=0 recovers original DGPPO.
    # Outside the certificate-safe set, recover with DGPPO's original residual.
    local_floor = (1.0 - comp_margin_frac) * (1.0 - alpha * dt) * values
    next_violation = jnp.maximum((next_values - local_floor) / dt, 0.0)
    current_safe = (values <= 0).all(axis=(-2, -1), keepdims=True)
    raw_violation = jnp.where(
        current_safe, jnp.maximum(compensated, next_violation), positive)
    if recovery_horizon:
        gap = recovery_gap(values, next_values, dt, alpha, recovery_horizon)
        raw_violation = jnp.maximum(raw_violation, jnp.minimum(positive, gap))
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

    def __init__(self, *args, comp_margin_frac: float = 1.0, recovery_horizon: int = 0, **kwargs):
        if not 0.0 <= float(comp_margin_frac) <= 1.0:
            raise ValueError(f'comp_margin_frac must be in [0, 1], got {comp_margin_frac}')
        self.comp_margin_frac = float(comp_margin_frac)
        self.recovery_horizon = recovery_horizon
        super().__init__(*args, **kwargs)
        if not 0 <= recovery_horizon < self._env.max_episode_steps - 1:
            raise ValueError('recovery_horizon must leave at least one complete window')

    @property
    def config(self):
        return super().config | {
            'composition_advantage': 'local_compensated',
            'comp_margin_frac': self.comp_margin_frac,
            'recovery_horizon': self.recovery_horizon,
        }

    def safety_advantage(self, values, next_values, task_advantage, step):
        task_allowed, penalty, current_safe, residual = local_compensation_terms(
            values, next_values, self._env.dt, self.alpha, self.cbf_eps,
            comp_margin_frac=self.comp_margin_frac, recovery_horizon=self.recovery_horizon)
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
        if self.recovery_horizon:
            old_gate, old_penalty, _, _ = local_compensation_terms(
                values, next_values, self._env.dt, self.alpha, self.cbf_eps, self.comp_margin_frac)
            # Compare all four gates on the same data, before any PPO update.
            args = (values, next_values, self._env.dt, self.alpha, self.cbf_eps)
            spatial = local_compensation_terms(*args)[0]
            recovery = local_compensation_terms(*args, recovery_horizon=self.recovery_horizon)[0]
            extra = spatial & (residual > 0).any(axis=-1)
            full = jnp.arange(values.shape[1]) + self.recovery_horizon + 1 < values.shape[1]
            eligible = extra & full[None, :, None]
            info.update({
                'joint/censored': (extra & ~eligible).sum(),
                'joint/eligible': eligible.sum(),
                'joint/closed_theta_only': (eligible & ~old_gate & recovery).sum(),
                'joint/closed_recovery_only': (eligible & old_gate & ~recovery).sum(),
                'joint/closed_both': (eligible & ~old_gate & ~recovery).sum(),
                'joint/kept': (eligible & old_gate & recovery).sum(),
                'recovery/closed': (old_gate & ~task_allowed).sum(),
                'recovery/extra_before': (old_gate & (residual > 0).any(axis=-1)).sum(),
                'recovery/penalty_increase': (penalty.max(-1) - old_penalty.max(-1)).sum(),
            })
        return -advantage, task_allowed.mean(), info
