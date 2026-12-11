"""Adapter wrapping native JAX CAMAR environments into dgppo's MultiAgentEnv interface."""

from __future__ import annotations

import pathlib
from typing import Any, NamedTuple, Optional, Tuple

import jax
import jax.numpy as jnp
import jax.random as jr
from camar.dynamics import DiffDriveDynamic
from camar.environment import Camar

from dgppo.env.base import MultiAgentEnv
from dgppo.env.camar.render import render_camar
from dgppo.trainer.data import Rollout
from dgppo.utils.graph import EdgeBlock, GetGraph, GraphsTuple
from dgppo.utils.typing import Action, Array, Cost, Done, Info, Reward, State


class CamarEnvState(NamedTuple):
    """JAX-pytree state carried inside GraphsTuple.env_states."""

    camar_state: Any
    key: Array

    @property
    def n_agent(self) -> int:
        return self.camar_state.physical_state.agent_pos.shape[0]


CamarEnvGraphsTuple = GraphsTuple[State, CamarEnvState]


def _agent_radii(camar_env: Camar, camar_state: Any) -> Array:
    if camar_env.homogeneous_agents:
        return jnp.full((camar_env.num_agents,), camar_env.map_generator.agent_rad, dtype=jnp.float32)
    return jnp.asarray(camar_state.sizes.agent_rad, dtype=jnp.float32)


def _landmark_radii(camar_env: Camar, camar_state: Any) -> Array:
    if camar_env.homogeneous_landmarks:
        return jnp.full((camar_env.num_landmarks,), camar_env.map_generator.landmark_rad, dtype=jnp.float32)
    return jnp.asarray(camar_state.sizes.landmark_rad, dtype=jnp.float32)


def _goal_radii(camar_env: Camar, camar_state: Any) -> Array:
    if camar_env.homogeneous_goals:
        return jnp.full((camar_env.num_agents,), camar_env.map_generator.goal_rad, dtype=jnp.float32)
    return jnp.asarray(camar_state.sizes.goal_rad, dtype=jnp.float32)


class CamarEnv(MultiAgentEnv):
    """Generic MultiAgentEnv adapter for CAMAR (HolonomicDynamic / DiffDriveDynamic).

    Key semantic alignment with DGPPO and CompositionalLocalDGPPO:
    - Keeps CAMAR's native continuous action space [-1, 1]^2 and exact sub-stepped
      physics; sets `env.dt = camar_env.step_dt = dynamic.dt * (frameskip + 1)`.
    - Never auto-resets inside an episode (`done = False` over fixed `max_step`),
      matching `dgppo.trainer.utils.rollout` and `compute_dec_ocp_gae`.
    - Computes exact per-agent signed circular clearance costs `(num_agents, 2)`
      for `(agent collisions, obs collisions)` over ALL agents and ALL landmarks,
      with DGPPO's signed margin convention (`<= 0` safe, `> 0` unsafe).
    - Keeps task reward free of collision penalties so `Vl` measures task progress
      and `Vh` handles safety constraints cleanly.
    - Supports two observation-to-graph modes:
      * `obs_mode="graph"` (default): local GNN graph with typed `AGENT`, `GOAL`,
        and per-agent `top_k_obs` closest landmark `OBS` nodes, plus `agent-agent`
        edges within `comm_radius` (suitable for DGPPO / Compose-DGCBF GNNs).
      * `obs_mode="native"`: strictly faithful to CAMAR's anonymous local
        penetration-vector observation (`camar_env.get_obs`), with no `agent-agent`
        message passing and no velocity/type leakage.
    """

    AGENT = 0
    GOAL = 1
    OBS = 2

    PARAMS = {
        "comm_radius": 0.5,
        "top_k_obs": 8,
        "window": 0.3,
        "frameskip": 7,
        "max_obs": 3,
        "contact_force": 500.0,
        "contact_margin": 0.001,
        "cost_margin": 0.5,
        "cost_include_border": True,
        "obs_mode": "graph",
        "reward_mode": "dgppo",
        "pos_shaping_factor": 1.0,
        "default_area_size": 1.5,
        "n_obs": 0,
    }

    def __init__(
        self,
        camar_env: Camar,
        max_step: int = 128,
        params: Optional[dict] = None,
    ):
        merged = dict(self.PARAMS)
        if params is not None:
            merged.update(params)

        self.camar_env = camar_env
        self._is_diffdrive = isinstance(camar_env.dynamic, DiffDriveDynamic)
        self._obs_mode = merged["obs_mode"]
        self._reward_mode = merged["reward_mode"]
        if self._obs_mode not in ("graph", "native"):
            raise ValueError(f"Unsupported obs_mode={self._obs_mode!r}; expected 'graph' or 'native'.")
        if self._reward_mode not in ("dgppo", "camar_task"):
            raise ValueError(f"Unsupported reward_mode={self._reward_mode!r}; expected 'dgppo' or 'camar_task'.")

        self._cost_include_border = bool(merged["cost_include_border"])
        border_landmarks = getattr(camar_env.map_generator, "border_landmarks", None)
        if not self._cost_include_border and border_landmarks is not None:
            self._num_cost_landmarks = int(camar_env.num_landmarks) - int(border_landmarks.shape[0])
        else:
            self._num_cost_landmarks = int(camar_env.num_landmarks)

        self._top_k_obs = min(int(merged["top_k_obs"]), self._num_cost_landmarks)
        merged["top_k_obs"] = self._top_k_obs
        merged["n_obs"] = self._num_cost_landmarks

        area_size = float(max(camar_env.width, camar_env.height))
        merged["default_area_size"] = area_size
        self.num_goals = int(camar_env.num_agents)

        super().__init__(
            num_agents=int(camar_env.num_agents),
            area_size=area_size,
            max_step=int(max_step),
            dt=float(camar_env.step_dt),
            params=merged,
        )

    @property
    def n_cost(self) -> int:
        return 2

    @property
    def cost_components(self) -> Tuple[str, ...]:
        return "agent collisions", "obs collisions"

    @property
    def state_dim(self) -> int:
        # Holonomic: [x, y, vx, vy]
        # DiffDrive: [x, y, vx, vy, cos(theta), sin(theta)]
        return 6 if self._is_diffdrive else 4

    @property
    def node_dim(self) -> int:
        if self._obs_mode == "native":
            # [vec_x, vec_y, is_obs, is_goal, is_agent]
            return 5
        # [state_dim, goal_rel_x, goal_rel_y, radius, is_obs, is_goal, is_agent]
        return self.state_dim + 6

    @property
    def edge_dim(self) -> int:
        if self._obs_mode == "native":
            # [vec_x, vec_y]
            return 2
        # [dx, dy, dvx, dvy, r_sum]
        return 5

    @property
    def action_dim(self) -> int:
        return int(self.camar_env.action_size)

    def _extract_agent_kinematics(self, camar_state: Any) -> State:
        phys = camar_state.physical_state
        pos = jnp.asarray(phys.agent_pos, dtype=jnp.float32)
        vel = jnp.asarray(phys.agent_vel, dtype=jnp.float32)
        if self._is_diffdrive:
            angle = jnp.asarray(phys.agent_angle, dtype=jnp.float32)
            return jnp.concatenate([pos, vel, jnp.cos(angle), jnp.sin(angle)], axis=-1)
        return jnp.concatenate([pos, vel], axis=-1)

    def reset(self, key: Array) -> CamarEnvGraphsTuple:
        reset_key, next_key = jr.split(key)
        _, camar_state = self.camar_env.reset(reset_key)
        env_state = CamarEnvState(camar_state=camar_state, key=next_key)
        return self.get_graph(env_state)

    def step(
        self,
        graph: CamarEnvGraphsTuple,
        action: Action,
        get_eval_info: bool = False,
    ) -> Tuple[CamarEnvGraphsTuple, Reward, Cost, Done, Info]:
        env_state: CamarEnvState = graph.env_states
        camar_state = env_state.camar_state
        step_key, next_key = jr.split(env_state.key)

        action = self.clip_action(action)
        _, next_camar_state, _, _, _ = self.camar_env.step(step_key, camar_state, action)

        # When outer border walls are excluded from safety cost (matching MPE/LiDAR's
        # clipped arena semantics), hard-clip agent positions inside the arena bounds
        # so high-acceleration policies cannot tunnel past the soft border circles.
        if not self._cost_include_border:
            agent_rad = _agent_radii(self.camar_env, next_camar_state)[:, None]
            half_w = float(self.camar_env.width) / 2.0
            half_h = float(self.camar_env.height) / 2.0
            pos = next_camar_state.physical_state.agent_pos
            vel = next_camar_state.physical_state.agent_vel
            lim_x = jnp.maximum(half_w - agent_rad, 0.0)
            lim_y = jnp.maximum(half_h - agent_rad, 0.0)
            clipped_x = jnp.clip(pos[:, 0:1], -lim_x, lim_x)
            clipped_y = jnp.clip(pos[:, 1:2], -lim_y, lim_y)
            clipped_pos = jnp.concatenate([clipped_x, clipped_y], axis=-1)
            hit_x = ((pos[:, 0:1] > lim_x) & (vel[:, 0:1] > 0.0)) | ((pos[:, 0:1] < -lim_x) & (vel[:, 0:1] < 0.0))
            hit_y = ((pos[:, 1:2] > lim_y) & (vel[:, 1:2] > 0.0)) | ((pos[:, 1:2] < -lim_y) & (vel[:, 1:2] < 0.0))
            clipped_vel = jnp.concatenate(
                [jnp.where(hit_x, 0.0, vel[:, 0:1]), jnp.where(hit_y, 0.0, vel[:, 1:2])],
                axis=-1,
            )
            next_phys = next_camar_state.physical_state.replace(
                agent_pos=clipped_pos, agent_vel=clipped_vel
            )
            next_camar_state = next_camar_state.replace(physical_state=next_phys)

        # Match DGPPO's cost timing: h(s_t) evaluated at current state before transition.
        cost = self.get_cost(graph)
        reward = self.get_reward(camar_state, action, next_camar_state)
        done = jnp.array(False)

        next_env_state = CamarEnvState(camar_state=next_camar_state, key=next_key)
        next_graph = self.get_graph(next_env_state)

        info: Info = {}
        if get_eval_info:
            info = {
                "on_goal": next_camar_state.on_goal,
                "success_rate": next_camar_state.on_goal.astype(jnp.float32).mean(),
                "all_on_goal": next_camar_state.on_goal.all(),
                "is_collision": next_camar_state.is_collision,
                "num_collisions": next_camar_state.num_collisions,
            }

        assert reward.shape == tuple()
        assert cost.shape == (self.num_agents, self.n_cost)
        return next_graph, reward, cost, done, info

    def get_reward(self, camar_state: Any, action: Action, next_camar_state: Any) -> Reward:
        if self._reward_mode == "camar_task":
            old_dist = jnp.linalg.norm(
                camar_state.physical_state.agent_pos - camar_state.goal_pos, axis=-1
            )
            new_dist = jnp.linalg.norm(
                next_camar_state.physical_state.agent_pos - next_camar_state.goal_pos, axis=-1
            )
            on_goal = next_camar_state.on_goal.astype(jnp.float32)
            all_on_goal = next_camar_state.on_goal.all().astype(jnp.float32)
            per_agent = (
                0.5 * on_goal
                + 0.5 * all_on_goal
                + self._params["pos_shaping_factor"] * (old_dist - new_dist)
            )
            return per_agent.mean().astype(jnp.float32)

        # Default "dgppo" mode: scale-matched dense goal tracking + arrival bonus,
        # without collision penalty (safety is handled purely by Vh / get_cost).
        agent_pos = camar_state.physical_state.agent_pos
        goal_pos = camar_state.goal_pos
        goal_rad = _goal_radii(self.camar_env, camar_state)
        dist2goal = jnp.linalg.norm(goal_pos - agent_pos, axis=-1)
        norm_dist = dist2goal / jnp.maximum(self.area_size, 1e-6)

        reward = jnp.zeros((), dtype=jnp.float32)
        reward -= norm_dist.mean() * 0.015
        reward -= jnp.where(dist2goal > goal_rad, 1.0, 0.0).mean() * 0.001
        reward -= (jnp.linalg.norm(action, axis=-1) ** 2).mean() * 0.0001
        return reward.astype(jnp.float32)

    def get_raw_cost(self, camar_state: Any) -> Cost:
        """Return exact unshifted signed circular clearance `(num_agents, 2)`.

        Negative values indicate positive physical clearance (safe);
        positive values indicate geometric penetration (collision).
        """
        agent_pos = jnp.asarray(camar_state.physical_state.agent_pos, dtype=jnp.float32)
        landmark_pos = jnp.asarray(camar_state.landmark_pos, dtype=jnp.float32)
        agent_rad = _agent_radii(self.camar_env, camar_state)
        landmark_rad = _landmark_radii(self.camar_env, camar_state)

        # Channel 0: pairwise agent-agent clearance over all agents.
        if self.num_agents > 1:
            diff_aa = agent_pos[:, None, :] - agent_pos[None, :, :]
            dist_aa = jnp.linalg.norm(diff_aa, axis=-1)
            sep_aa = agent_rad[:, None] + agent_rad[None, :]
            signed_aa = sep_aa - dist_aa
            signed_aa = signed_aa - jnp.eye(self.num_agents, dtype=jnp.float32) * 1e6
            agent_cost = jnp.max(signed_aa, axis=1)
        else:
            agent_cost = jnp.full((self.num_agents,), -1.0, dtype=jnp.float32)

        # Channel 1: agent-landmark clearance over all safety-active landmarks.
        if self._num_cost_landmarks > 0:
            active_pos = landmark_pos[: self._num_cost_landmarks]
            active_rad = landmark_rad[: self._num_cost_landmarks]
            diff_al = agent_pos[:, None, :] - active_pos[None, :, :]
            dist_al = jnp.linalg.norm(diff_al, axis=-1)
            sep_al = agent_rad[:, None] + active_rad[None, :]
            obs_cost = jnp.max(sep_al - dist_al, axis=1)
        else:
            obs_cost = jnp.full((self.num_agents,), -1.0, dtype=jnp.float32)

        cost = jnp.stack([agent_cost, obs_cost], axis=-1)
        assert cost.shape == (self.num_agents, self.n_cost)
        return cost

    def get_cost(self, graph: CamarEnvGraphsTuple) -> Cost:
        raw_cost = self.get_raw_cost(graph.env_states.camar_state)
        eps = float(self._params["cost_margin"])
        cost = jnp.where(raw_cost <= 0.0, raw_cost - eps, raw_cost + eps)
        return jnp.clip(cost, a_min=-1.0, a_max=1.0)

    def _get_graph_full(self, env_state: CamarEnvState) -> CamarEnvGraphsTuple:
        camar_state = env_state.camar_state
        agent_kin = self._extract_agent_kinematics(camar_state)  # (N, state_dim)
        agent_pos = agent_kin[:, :2]
        agent_vel = agent_kin[:, 2:4]
        goal_pos = jnp.asarray(camar_state.goal_pos, dtype=jnp.float32)
        landmark_pos = jnp.asarray(camar_state.landmark_pos, dtype=jnp.float32)

        agent_rad = _agent_radii(self.camar_env, camar_state)
        goal_rad = _goal_radii(self.camar_env, camar_state)
        landmark_rad = _landmark_radii(self.camar_env, camar_state)

        k_obs = self._top_k_obs
        n_obs_nodes = self.num_agents * k_obs
        n_nodes = self.num_agents + self.num_goals + n_obs_nodes

        # Per-agent top-k closest safety-active landmarks (exact clearance ranking).
        if k_obs > 0:
            active_pos = landmark_pos[: self._num_cost_landmarks]
            active_rad = landmark_rad[: self._num_cost_landmarks]
            diff_al = agent_pos[:, None, :] - active_pos[None, :, :]  # (N, M_active, 2)
            dist_al = jnp.linalg.norm(diff_al, axis=-1)  # (N, M_active)
            clear_al = dist_al - (agent_rad[:, None] + active_rad[None, :])
            neg_clear, top_idx = jax.lax.top_k(-clear_al, k_obs)  # (N, K)
            top_clear = -neg_clear  # (N, K)
            top_pos = active_pos[top_idx]  # (N, K, 2)
            top_rad = active_rad[top_idx]  # (N, K)
            obs_pos_flat = top_pos.reshape(n_obs_nodes, 2)
            obs_rad_flat = top_rad.reshape(n_obs_nodes)
        else:
            top_clear = jnp.zeros((self.num_agents, 0), dtype=jnp.float32)
            top_pos = jnp.zeros((self.num_agents, 0, 2), dtype=jnp.float32)
            top_rad = jnp.zeros((self.num_agents, 0), dtype=jnp.float32)
            obs_pos_flat = jnp.zeros((0, 2), dtype=jnp.float32)
            obs_rad_flat = jnp.zeros((0,), dtype=jnp.float32)

        # Build node features: [state_dim, goal_rel_x, goal_rel_y, rad, is_obs, is_goal, is_agent]
        # Embedding ego relative goal vector directly on agent nodes ensures the GNN's
        # residual skip path always retains goal direction even when obstacle edges dominate attention.
        goal_rel = goal_pos - agent_pos
        node_feats = jnp.zeros((n_nodes, self.node_dim), dtype=jnp.float32)
        node_feats = node_feats.at[: self.num_agents, : self.state_dim].set(agent_kin)
        node_feats = node_feats.at[: self.num_agents, self.state_dim : self.state_dim + 2].set(goal_rel)
        node_feats = node_feats.at[: self.num_agents, self.state_dim + 2].set(agent_rad)
        node_feats = node_feats.at[: self.num_agents, self.state_dim + 5].set(1.0)

        goal_slice = slice(self.num_agents, self.num_agents + self.num_goals)
        node_feats = node_feats.at[goal_slice, :2].set(goal_pos)
        node_feats = node_feats.at[goal_slice, self.state_dim + 2].set(goal_rad)
        node_feats = node_feats.at[goal_slice, self.state_dim + 4].set(1.0)

        if n_obs_nodes > 0:
            obs_slice = slice(self.num_agents + self.num_goals, n_nodes)
            node_feats = node_feats.at[obs_slice, :2].set(obs_pos_flat)
            node_feats = node_feats.at[obs_slice, self.state_dim + 2].set(obs_rad_flat)
            node_feats = node_feats.at[obs_slice, self.state_dim + 3].set(1.0)

        # Node types
        node_type = -jnp.ones((n_nodes,), dtype=jnp.int32)
        node_type = node_type.at[: self.num_agents].set(self.AGENT)
        node_type = node_type.at[goal_slice].set(self.GOAL)
        if n_obs_nodes > 0:
            node_type = node_type.at[self.num_agents + self.num_goals :].set(self.OBS)

        # Node states (shape: n_nodes, state_dim)
        goal_states = jnp.zeros((self.num_goals, self.state_dim), dtype=jnp.float32).at[:, :2].set(goal_pos)
        if n_obs_nodes > 0:
            obs_states = jnp.zeros((n_obs_nodes, self.state_dim), dtype=jnp.float32).at[:, :2].set(obs_pos_flat)
            states = jnp.concatenate([agent_kin, goal_states, obs_states], axis=0)
        else:
            states = jnp.concatenate([agent_kin, goal_states], axis=0)

        comm_radius = float(self._params["comm_radius"])
        id_agent = jnp.arange(self.num_agents)

        # 1) agent <- agent edges within comm_radius
        pos_diff_aa = agent_pos[:, None, :] - agent_pos[None, :, :]
        vel_diff_aa = agent_vel[:, None, :] - agent_vel[None, :, :]
        rad_sum_aa = (agent_rad[:, None] + agent_rad[None, :])[:, :, None]
        edge_feats_aa = jnp.concatenate([pos_diff_aa, vel_diff_aa, rad_sum_aa], axis=-1)
        dist_aa = jnp.linalg.norm(pos_diff_aa, axis=-1)
        dist_aa = dist_aa + jnp.eye(self.num_agents, dtype=jnp.float32) * (comm_radius + 1.0)
        mask_aa = jnp.less(dist_aa, comm_radius)
        edge_blocks = [EdgeBlock(edge_feats_aa, mask_aa, id_agent, id_agent)]

        # 2) agent <- own goal edges (1-to-1)
        goal_pos_diff = agent_pos - goal_pos
        goal_edge_feats = jnp.concatenate([goal_pos_diff, agent_vel, goal_rad[:, None]], axis=-1)
        for i in range(self.num_agents):
            edge_blocks.append(
                EdgeBlock(
                    goal_edge_feats[i][None, None, :],
                    jnp.ones((1, 1), dtype=jnp.bool_),
                    jnp.array([i]),
                    jnp.array([self.num_agents + i]),
                )
            )

        # 3) agent <- top-k closest landmark edges within comm_radius
        if k_obs > 0:
            base_obs_id = self.num_agents + self.num_goals
            for i in range(self.num_agents):
                obs_ids_i = jnp.arange(base_obs_id + i * k_obs, base_obs_id + (i + 1) * k_obs)
                pos_diff_i = agent_pos[i][None, :] - top_pos[i]  # (K, 2)
                vel_i = jnp.broadcast_to(agent_vel[i][None, :], (k_obs, 2))
                rad_sum_i = (agent_rad[i] + top_rad[i])[:, None]
                feats_i = jnp.concatenate([pos_diff_i, vel_i, rad_sum_i], axis=-1)
                mask_i = jnp.less(top_clear[i], comm_radius)[None, :]
                edge_blocks.append(
                    EdgeBlock(feats_i[None, :, :], mask_i, jnp.array([i]), obs_ids_i)
                )

        return GetGraph(
            nodes=node_feats,
            node_type=node_type,
            edge_blocks=edge_blocks,
            env_states=env_state,
            states=states,
        ).to_padded()

    def _get_graph_native(self, env_state: CamarEnvState) -> CamarEnvGraphsTuple:
        """Construct a leak-free private-observation graph from CAMAR's native `get_obs`."""
        camar_state = env_state.camar_state
        native_obs = self.camar_env.get_obs(camar_state)  # (N, 2 + 2*max_obs)
        max_obs = self.camar_env.max_obs
        obs_reshaped = native_obs.reshape(self.num_agents, max_obs + 1, 2)
        ego_goal_vec = obs_reshaped[:, 0, :]  # (N, 2)
        obj_vecs = obs_reshaped[:, 1:, :]  # (N, max_obs, 2)

        n_obj_nodes = self.num_agents * max_obs
        n_nodes = self.num_agents + self.num_goals + n_obj_nodes

        node_feats = jnp.zeros((n_nodes, self.node_dim), dtype=jnp.float32)
        # Agent nodes carry only type indicator (no velocity or global coordinate leakage).
        node_feats = node_feats.at[: self.num_agents, 4].set(1.0)

        goal_slice = slice(self.num_agents, self.num_agents + self.num_goals)
        node_feats = node_feats.at[goal_slice, :2].set(ego_goal_vec)
        node_feats = node_feats.at[goal_slice, 3].set(1.0)

        if n_obj_nodes > 0:
            obj_slice = slice(self.num_agents + self.num_goals, n_nodes)
            node_feats = node_feats.at[obj_slice, :2].set(obj_vecs.reshape(n_obj_nodes, 2))
            node_feats = node_feats.at[obj_slice, 2].set(1.0)

        node_type = -jnp.ones((n_nodes,), dtype=jnp.int32)
        node_type = node_type.at[: self.num_agents].set(self.AGENT)
        node_type = node_type.at[goal_slice].set(self.GOAL)
        if n_obj_nodes > 0:
            node_type = node_type.at[self.num_agents + self.num_goals :].set(self.OBS)

        # Keep true kinematics in `states` for rendering/evaluation only (never fed to GNN).
        agent_kin = self._extract_agent_kinematics(camar_state)
        goal_states = jnp.zeros((self.num_goals, self.state_dim), dtype=jnp.float32).at[:, :2].set(
            jnp.asarray(camar_state.goal_pos, dtype=jnp.float32)
        )
        obs_states = jnp.zeros((n_obj_nodes, self.state_dim), dtype=jnp.float32)
        states = jnp.concatenate([agent_kin, goal_states, obs_states], axis=0)

        edge_blocks = []
        base_obj_id = self.num_agents + self.num_goals
        for i in range(self.num_agents):
            edge_blocks.append(
                EdgeBlock(
                    ego_goal_vec[i][None, None, :],
                    jnp.ones((1, 1), dtype=jnp.bool_),
                    jnp.array([i]),
                    jnp.array([self.num_agents + i]),
                )
            )
            if max_obs > 0:
                obj_ids_i = jnp.arange(base_obj_id + i * max_obs, base_obj_id + (i + 1) * max_obs)
                active_i = (jnp.linalg.norm(obj_vecs[i], axis=-1) > 0.0)[None, :]
                edge_blocks.append(
                    EdgeBlock(obj_vecs[i][None, :, :], active_i, jnp.array([i]), obj_ids_i)
                )

        return GetGraph(
            nodes=node_feats,
            node_type=node_type,
            edge_blocks=edge_blocks,
            env_states=env_state,
            states=states,
        ).to_padded()

    def get_graph(self, env_state: CamarEnvState) -> CamarEnvGraphsTuple:
        if self._obs_mode == "native":
            return self._get_graph_native(env_state)
        return self._get_graph_full(env_state)

    def state_lim(self, state: Optional[State] = None) -> Tuple[State, State]:
        half_w = float(self.camar_env.width) / 2.0
        half_h = float(self.camar_env.height) / 2.0
        if self._is_diffdrive:
            vmax = float(max(abs(self.camar_env.dynamic.linear_speed_max), abs(self.camar_env.dynamic.linear_speed_min)))
            lower = jnp.array([-half_w, -half_h, -vmax, -vmax, -1.0, -1.0], dtype=jnp.float32)
            upper = jnp.array([half_w, half_h, vmax, vmax, 1.0, 1.0], dtype=jnp.float32)
            return lower, upper
        vmax = float(self.camar_env.dynamic.max_speed) if self.camar_env.dynamic.max_speed >= 0 else 10.0
        lower = jnp.array([-half_w, -half_h, -vmax, -vmax], dtype=jnp.float32)
        upper = jnp.array([half_w, half_h, vmax, vmax], dtype=jnp.float32)
        return lower, upper

    def action_lim(self) -> Tuple[Action, Action]:
        low = jnp.full((self.action_dim,), float(self.camar_env.action_spaces.low), dtype=jnp.float32)
        high = jnp.full((self.action_dim,), float(self.camar_env.action_spaces.high), dtype=jnp.float32)
        return low, high

    def render_video(
        self,
        rollout: Rollout,
        video_path: pathlib.Path,
        Ta_is_unsafe=None,
        viz_opts: dict = None,
        dpi: int = 100,
        **kwargs,
    ) -> None:
        render_camar(
            rollout=rollout,
            camar_env=self.camar_env,
            video_path=video_path,
            Ta_is_unsafe=Ta_is_unsafe,
            viz_opts=viz_opts,
            dpi=dpi,
            num_cost_landmarks=self._num_cost_landmarks,
            **kwargs,
        )
