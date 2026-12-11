"""DGPPO with a signed, joint safety-critic constraint update.

This changes only the actor's safety advantage. It does not enforce actions
at execution time or certify the learned critic.
"""

import jax.numpy as jnp

from .dgppo import DGPPO


def composition_terms(values, next_values, dt, alpha, cbf_eps):
    """Return joint feasibility and per-agent penalty for each rollout step.

    Inputs have shape [batch, time, agent, cost]. Compensation is eliminated:
    its existence is equivalent to next_values <= 0 for every agent and
    sum_agent(next_values - (1-alpha*dt)*values) <= 0 for every cost.
    """
    residual_rate = (next_values - values) / dt + alpha * values
    global_rate = residual_rate.sum(axis=-2)
    next_safe = (next_values <= 0).all(axis=(-2, -1))
    global_safe = (global_rate <= 0).all(axis=-1)
    joint_feasible = next_safe & global_safe

    # Both penalties have the original derivative units. Split the global
    # residual equally among agents because the actor loss is per agent.
    local_penalty = jnp.maximum(next_values / dt + cbf_eps, 0).max(axis=-1)
    global_penalty = jnp.maximum(global_rate / values.shape[-2] + cbf_eps, 0).max(axis=-1)
    penalty = jnp.maximum(local_penalty, global_penalty[:, :, None])
    compensated = ((values <= 0).all(axis=-2)
                   & (residual_rate > 0).any(axis=-2)
                   & (next_values <= 0).all(axis=-2)
                   & (global_rate <= 0))
    return joint_feasible, penalty, residual_rate, compensated


class ComposeDGPPO(DGPPO):
    """Centralized training of the joint constraint; distributed actor at test time."""

    _LOCAL_COST_ENVS = frozenset({
        'MPETarget', 'MPESpread', 'MPELine', 'MPEFormation', 'MPECorridor',
        'LidarSpread', 'LidarTarget', 'LidarLine', 'LidarBicycleTarget',
        'CamarEnv', 'CamarRandomGrid', 'CamarCorridor', 'CamarCrossroads',
        'CamarDiffDriveRandomGrid',
    })

    def __init__(self, env, *args, **kwargs):
        if type(env).__name__ not in self._LOCAL_COST_ENVS:
            raise ValueError('compose_dgppo currently supports only environments with local cost channels')
        kappa = kwargs.get('alpha', 10.0) * env.dt
        if not 0 < kappa < 1:
            raise ValueError(f'compose_dgppo requires 0 < alpha * dt < 1, got {kappa}')
        super().__init__(env, *args, **kwargs)

    @property
    def config(self):
        return super().config | {'composition_scope': 'all_agents_per_cost'}

    def safety_advantage(self, values, next_values, task_advantage, step):
        feasible, penalty, residual_rate, compensated = composition_terms(
            values, next_values, self._env.dt, self.alpha, self.cbf_eps)
        initially_safe = (values <= 0).all(axis=(-2, -1))
        local_feasible = (residual_rate <= 0).all(axis=(-2, -1))
        safe_count = jnp.maximum(initially_safe.sum(), 1)
        advantage = jnp.where(feasible[:, :, None], task_advantage,
                              jnp.zeros_like(task_advantage))
        weight = self.cbf_schedule_fn(step) if self.cbf_schedule else self.cbf_weight
        advantage += penalty * weight
        info = {
            'composition/compensated_fraction': compensated.mean(),
            'composition/joint_feasible_fraction': feasible.mean(),
            'composition/local_residual_feasible_fraction': local_feasible.mean(),
            'composition/next_safe_fraction': (next_values <= 0).all(axis=(-2, -1)).mean(),
            'composition/initial_safe_fraction': initially_safe.mean(),
            'composition/joint_feasible_given_initial_safe': (feasible & initially_safe).sum() / safe_count,
            'composition/local_feasible_given_initial_safe': (local_feasible & initially_safe).sum() / safe_count,
        }
        return -advantage, feasible.mean(), info
