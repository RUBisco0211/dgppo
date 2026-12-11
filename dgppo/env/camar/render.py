"""Matplotlib rollout video renderer for CAMAR environments."""

from __future__ import annotations

import pathlib

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from dgppo.trainer.data import Rollout


def render_camar(
    rollout: Rollout,
    camar_env,
    video_path: pathlib.Path,
    Ta_is_unsafe=None,
    viz_opts: dict = None,
    dpi: int = 100,
    fps: int = 20,
    num_cost_landmarks: int | None = None,
    **kwargs,
) -> None:
    """Render a single episode rollout of CamarEnv to mp4 or gif."""
    video_path = pathlib.Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    viz_opts = viz_opts or {}

    env_states = rollout.graph.env_states
    if env_states is None:
        raise ValueError("render_camar requires rollout.graph.env_states to be present.")

    camar_state = env_states.camar_state
    agent_pos = np.asarray(camar_state.physical_state.agent_pos)  # (T, N, 2)
    goal_pos = np.asarray(camar_state.goal_pos)  # (T, N, 2)
    landmark_pos = np.asarray(camar_state.landmark_pos)  # (T, M, 2)
    has_angle = hasattr(camar_state.physical_state, "agent_angle")
    agent_angle = np.asarray(camar_state.physical_state.agent_angle) if has_angle else None

    T, n_agents, _ = agent_pos.shape
    n_landmarks = landmark_pos.shape[1]

    if camar_env.homogeneous_agents:
        agent_rads = np.full((n_agents,), float(camar_env.map_generator.agent_rad))
    else:
        agent_rads = np.asarray(camar_state.sizes.agent_rad[0])

    if camar_env.homogeneous_goals:
        goal_rads = np.full((n_agents,), float(camar_env.map_generator.goal_rad))
    else:
        goal_rads = np.asarray(camar_state.sizes.goal_rad[0])

    if camar_env.homogeneous_landmarks:
        landmark_rads = np.full((n_landmarks,), float(camar_env.map_generator.landmark_rad))
    else:
        landmark_rads = np.asarray(camar_state.sizes.landmark_rad[0])

    if Ta_is_unsafe is None:
        unsafe = np.asarray(rollout.costs).max(axis=-1) >= 1e-6
    else:
        unsafe = np.asarray(Ta_is_unsafe, dtype=bool)
    rewards = np.asarray(rollout.rewards)
    costs = np.asarray(rollout.costs)

    half_w = float(camar_env.width) / 2.0 + float(landmark_rads.max() if n_landmarks > 0 else 0.1)
    half_h = float(camar_env.height) / 2.0 + float(landmark_rads.max() if n_landmarks > 0 else 0.1)

    fig, ax = plt.subplots(figsize=(6, 6), dpi=dpi)
    ax.set_xlim(-half_w, half_w)
    ax.set_ylim(-half_h, half_h)
    ax.set_aspect("equal", adjustable="box")
    ax.set_facecolor("#f8f9fa")

    cmap = plt.get_cmap("tab20")
    agent_colors = [cmap(i % 20) for i in range(n_agents)]

    # Static obstacles (draw safety-active internal obstacles dark, passive borders light)
    active_lm = n_landmarks if num_cost_landmarks is None else int(num_cost_landmarks)
    lm_patches = []
    for k in range(n_landmarks):
        is_cost_lm = k < active_lm
        patch = Circle(
            (landmark_pos[0, k, 0], landmark_pos[0, k, 1]),
            radius=float(landmark_rads[k]),
            facecolor="#495057" if is_cost_lm else "#ced4da",
            edgecolor="#343a40" if is_cost_lm else "#adb5bd",
            linewidth=0.5,
            zorder=2,
        )
        ax.add_patch(patch)
        lm_patches.append(patch)

    goal_patches = []
    agent_patches = []
    trail_lines = []
    heading_lines = []
    for i in range(n_agents):
        g_patch = Circle(
            (goal_pos[0, i, 0], goal_pos[0, i, 1]),
            radius=max(float(goal_rads[i]), 0.015),
            facecolor="none",
            edgecolor=agent_colors[i],
            linestyle="--",
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(g_patch)
        goal_patches.append(g_patch)

        a_patch = Circle(
            (agent_pos[0, i, 0], agent_pos[0, i, 1]),
            radius=float(agent_rads[i]),
            facecolor=agent_colors[i],
            edgecolor="black",
            linewidth=0.9,
            zorder=5,
        )
        ax.add_patch(a_patch)
        agent_patches.append(a_patch)

        (line,) = ax.plot([], [], color=agent_colors[i], alpha=0.45, linewidth=1.2, zorder=4)
        trail_lines.append(line)

        if has_angle:
            (hline,) = ax.plot([], [], color="black", linewidth=1.2, zorder=6)
            heading_lines.append(hline)

    title = ax.set_title("")

    def _update(t: int):
        for i in range(n_agents):
            x, y = agent_pos[t, i, 0], agent_pos[t, i, 1]
            agent_patches[i].center = (x, y)
            goal_patches[i].center = (goal_pos[t, i, 0], goal_pos[t, i, 1])
            if unsafe[t, i]:
                agent_patches[i].set_facecolor("#e03131")
                agent_patches[i].set_edgecolor("#7f0000")
            else:
                agent_patches[i].set_facecolor(agent_colors[i])
                agent_patches[i].set_edgecolor("black")

            start_t = max(0, t - 25)
            trail_lines[i].set_data(agent_pos[start_t : t + 1, i, 0], agent_pos[start_t : t + 1, i, 1])

            if has_angle:
                ang = float(agent_angle[t, i, 0])
                r = float(agent_rads[i])
                heading_lines[i].set_data([x, x + r * np.cos(ang)], [y, y + r * np.sin(ang)])

        step_cost = float(np.maximum(costs[t], 0.0).max())
        n_unsafe = int(unsafe[t].sum())
        title.set_text(
            f"step {t + 1}/{T} | r={float(rewards[t]):.4f} | max_cost+={step_cost:.3f} | unsafe={n_unsafe}/{n_agents}"
        )
        return agent_patches + goal_patches + trail_lines + heading_lines + [title]

    anim = animation.FuncAnimation(fig, _update, frames=T, interval=1000 // fps, blit=False)
    try:
        if video_path.suffix.lower() == ".gif":
            anim.save(str(video_path), writer="pillow", fps=fps, dpi=dpi)
        else:
            anim.save(str(video_path), writer="ffmpeg", fps=fps, dpi=dpi)
    finally:
        plt.close(fig)
