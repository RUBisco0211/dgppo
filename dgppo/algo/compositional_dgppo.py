"""Compositional DGCBF policy update with a shared joint safety advantage."""

import jax.numpy as jnp

from .compose_dgppo import ComposeDGPPO


def compositional_terms(values, next_values, dt, alpha, cbf_eps):
    """Compute joint feasibility and penalty for each [batch, time] transition.

    The last two axes of the inputs are [agent, cost]. Cost channels are
    independent: compensation is allowed only between agents in one channel.
    """
    residual_rate = (next_values - values) / dt + alpha * values
    global_rate = residual_rate.mean(axis=-2)
    global_violation = jnp.maximum(global_rate + cbf_eps, 0)
    local_violation = jnp.maximum(next_values / dt, 0).max(axis=-2)
    joint_penalty = (global_violation + local_violation).max(axis=-1)

    global_ok = (global_rate <= 0).all(axis=-1)
    local_ok = (next_values <= 0).all(axis=(-2, -1))
    joint_feasible = global_ok & local_ok
    return joint_feasible, joint_penalty, residual_rate, global_ok, local_ok


class CompositionalDGPPO(ComposeDGPPO):
    """Keep DGPPO's critics and PPO update; share one joint safety penalty."""

    @property
    def config(self):
        return super().config | {'composition_advantage': 'joint_shared_sum'}

    def safety_advantage(self, values, next_values, task_advantage, step):
        feasible, penalty, residual_rate, global_ok, local_ok = compositional_terms(
            values, next_values, self._env.dt, self.alpha, self.cbf_eps)
        initially_safe = (values <= 0).all(axis=(-2, -1))
        original_ok = (residual_rate <= 0).all(axis=(-2, -1))
        compensable = initially_safe & ~original_ok & feasible
        safe_count = jnp.maximum(initially_safe.sum(), 1)
        original_violation_count = jnp.maximum((initially_safe & ~original_ok).sum(), 1)

        weight = self.cbf_schedule_fn(step) if self.cbf_schedule else self.cbf_weight
        advantage = jnp.where(feasible[:, :, None], task_advantage,
                              jnp.zeros_like(task_advantage))
        advantage += weight * penalty[:, :, None]
        info = {
            'composition/joint_feasible_fraction': feasible.mean(),
            'composition/global_feasible_fraction': global_ok.mean(),
            'composition/next_safe_fraction': local_ok.mean(),
            'composition/initial_safe_fraction': initially_safe.mean(),
            'composition/compensable_given_initial_safe': compensable.sum() / safe_count,
            'composition/compensation_success_rate': compensable.sum() / original_violation_count,
            'composition/joint_feasible_given_initial_safe': (feasible & initially_safe).sum() / safe_count,
            'composition/local_feasible_given_initial_safe': (original_ok & initially_safe).sum() / safe_count,
            'composition/joint_penalty_mean': penalty.mean(),
        }
        return -advantage, feasible.mean(), info
