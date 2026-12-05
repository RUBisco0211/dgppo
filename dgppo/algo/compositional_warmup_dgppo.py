"""Compositional DGPPO with a temporary task-advantage gate warmup."""

import jax.numpy as jnp

from .compositional_dgppo import CompositionalDGPPO, compositional_terms


class CompositionalWarmupDGPPO(CompositionalDGPPO):
    """Keep the joint safety penalty; gradually restore the strict task gate."""

    def __init__(self, env, *args, gate_warmup_steps=20_000, **kwargs):
        if gate_warmup_steps <= 0:
            raise ValueError('gate_warmup_steps must be positive')
        self.gate_warmup_steps = int(gate_warmup_steps)
        super().__init__(env, *args, **kwargs)

    @property
    def config(self):
        return super().config | {'gate_warmup_steps': self.gate_warmup_steps}

    def safety_advantage(self, values, next_values, task_advantage, step):
        strict_loss, safe_data, info = super().safety_advantage(
            values, next_values, task_advantage, step)
        feasible, _, _, _, _ = compositional_terms(
            values, next_values, self._env.dt, self.alpha, self.cbf_eps)
        beta = jnp.clip(1.0 - step / self.gate_warmup_steps, 0.0, 1.0)
        infeasible = ~feasible[:, :, None]
        loss = strict_loss - beta * infeasible * task_advantage
        task_multiplier = jnp.where(feasible, 1.0, beta)
        info = info | {
            'composition/gate_warmup_beta': beta,
            'composition/task_advantage_multiplier_mean': task_multiplier.mean(),
        }
        return loss, safe_data, info
