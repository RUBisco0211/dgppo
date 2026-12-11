"""Tests for the CAMAR -> dgppo MultiAgentEnv adapter layer."""

import pathlib
import tempfile

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
from camar.dynamics import HolonomicDynamic
from camar.environment import Camar
from camar.maps import random_grid

from dgppo.algo import make_algo
from dgppo.env import make_env
from dgppo.env.camar import CamarEnv
from dgppo.trainer.utils import test_rollout


REGISTERED_CAMAR_ENVS = (
    "CamarRandomGrid",
    "CamarCorridor",
    "CamarCrossroads",
    "CamarDiffDriveRandomGrid",
)


def test_registered_camar_envs_jit_and_vmap():
    for env_id in REGISTERED_CAMAR_ENVS:
        env = make_env(env_id=env_id, num_agents=4, max_step=32)
        assert np.isclose(env.dt, env.camar_env.step_dt), env_id
        assert 0.0 < 10.0 * env.dt < 1.0, env_id
        assert env.n_cost == 2
        assert env.action_dim == 2
        assert "n_obs" in env.params and env.params["n_obs"] == env._num_cost_landmarks

        keys = jr.split(jr.PRNGKey(0), 4)
        graphs = jax.jit(jax.vmap(env.reset))(keys)
        assert graphs.nodes.shape[0] == 4
        assert graphs.nodes.shape[-1] == env.node_dim
        assert graphs.edges.shape[-1] == env.edge_dim

        actions = jnp.zeros((4, env.num_agents, env.action_dim), dtype=jnp.float32)
        next_graphs, rewards, costs, dones, _ = jax.jit(jax.vmap(env.step))(graphs, actions)
        assert rewards.shape == (4,)
        assert costs.shape == (4, env.num_agents, 2)
        assert dones.shape == (4,)
        assert not bool(dones.any())
        assert bool(jnp.isfinite(rewards).all())
        assert bool(jnp.isfinite(costs).all())
        assert next_graphs.nodes.shape == graphs.nodes.shape


def test_signed_cost_matches_circular_geometry():
    env = make_env(env_id="CamarCorridor", num_agents=3, max_step=32)
    graph = env.reset(jr.PRNGKey(42))
    raw_cost = np.asarray(env.get_raw_cost(graph.env_states.camar_state))
    shifted_cost = np.asarray(env.get_cost(graph))

    # On reset in free room cells, agents should start separated from each other and walls.
    assert (raw_cost <= 0.0).all()
    assert (shifted_cost < 0.0).all()

    # Force agent 0 and agent 1 onto the exact same position -> agent collision channel > 0.
    st = graph.env_states.camar_state
    pos_overlap = st.physical_state.agent_pos.at[1].set(st.physical_state.agent_pos[0])
    st_aa = st.replace(physical_state=st.physical_state.replace(agent_pos=pos_overlap))
    raw_aa = np.asarray(env.get_raw_cost(st_aa))
    assert raw_aa[0, 0] > 0.0 and raw_aa[1, 0] > 0.0
    g_aa = env.get_graph(graph.env_states._replace(camar_state=st_aa))
    cost_aa = np.asarray(env.get_cost(g_aa))
    assert cost_aa[0, 0] > 0.0 and cost_aa[1, 0] > 0.0

    # Force agent 2 onto landmark 0 -> obstacle collision channel > 0.
    pos_obs = st.physical_state.agent_pos.at[2].set(st.landmark_pos[0])
    st_obs = st.replace(physical_state=st.physical_state.replace(agent_pos=pos_obs))
    raw_obs = np.asarray(env.get_raw_cost(st_obs))
    assert raw_obs[2, 1] > 0.0
    g_obs = env.get_graph(graph.env_states._replace(camar_state=st_obs))
    cost_obs = np.asarray(env.get_cost(g_obs))
    assert cost_obs[2, 1] > 0.0


def test_random_grid_excludes_border_cost_and_embeds_ego_goal():
    env = make_env(env_id="CamarRandomGrid", num_agents=4, max_step=32)
    assert env._num_cost_landmarks < env.camar_env.num_landmarks
    graph = env.reset(jr.PRNGKey(11))
    st = graph.env_states.camar_state

    # Ego relative goal vector must be directly embedded on agent node features.
    expected_goal_rel = np.asarray(st.goal_pos - st.physical_state.agent_pos)
    actual_goal_rel = np.asarray(graph.nodes[: env.num_agents, env.state_dim : env.state_dim + 2])
    np.testing.assert_allclose(actual_goal_rel, expected_goal_rel, atol=1e-6)

    # Internal obstacle overlap -> obs_cost > 0.
    pos_int = st.physical_state.agent_pos.at[0].set(st.landmark_pos[0])
    st_int = st.replace(physical_state=st.physical_state.replace(agent_pos=pos_int))
    assert float(env.get_raw_cost(st_int)[0, 1]) > 0.0

    # Outer border landmark overlap -> not counted as obs collision when cost_include_border=False
    # (move other agents away from border to keep test isolated to obs channel).
    border_pt = st.landmark_pos[-1]
    pos_bdr = st.physical_state.agent_pos.at[0].set(border_pt)
    # Check only if border point is separated from internal obstacles.
    int_dists = np.linalg.norm(np.asarray(st.landmark_pos[: env._num_cost_landmarks] - border_pt), axis=-1)
    if int_dists.min() > env.camar_env.map_generator.agent_rad + env.camar_env.map_generator.landmark_rad:
        st_bdr = st.replace(physical_state=st.physical_state.replace(agent_pos=pos_bdr))
        assert float(env.get_raw_cost(st_bdr)[0, 1]) <= 0.0

    # Pushing full-throttle toward the boundary must keep agents strictly inside the arena.
    g = graph
    push_action = jnp.ones((env.num_agents, env.action_dim), dtype=jnp.float32)
    step_jit = jax.jit(env.step)
    max_lim = float(env.camar_env.width) / 2.0 - float(env.camar_env.map_generator.agent_rad) + 1e-5
    for _ in range(80):
        g, _, _, _, _ = step_jit(g, push_action)
        pos_now = np.asarray(g.env_states.camar_state.physical_state.agent_pos)
        assert float(np.abs(pos_now).max()) <= max_lim


def test_native_obs_mode_and_heterogeneous_radii():
    camar_env = Camar(
        map_generator=random_grid(
            num_rows=6,
            num_cols=6,
            obstacle_density=0.1,
            num_agents=4,
            obstacle_size=0.25,
            agent_rad_range=(0.02, 0.04),
        ),
        dynamic=HolonomicDynamic(),
        frameskip=7,
        max_steps=32,
    )
    env = CamarEnv(
        camar_env=camar_env,
        max_step=32,
        params={"obs_mode": "native", "reward_mode": "camar_task"},
    )
    graph = jax.jit(env.reset)(jr.PRNGKey(7))
    # Agent node features in native mode must contain only the agent type indicator (no pos/vel leakage).
    agent_nodes = np.asarray(graph.nodes[: env.num_agents])
    np.testing.assert_allclose(agent_nodes[:, :4], 0.0)
    np.testing.assert_allclose(agent_nodes[:, 4], 1.0)

    next_graph, reward, cost, done, info = env.step(
        graph, jnp.zeros((env.num_agents, 2), dtype=jnp.float32), get_eval_info=True
    )
    assert np.isfinite(float(reward))
    assert cost.shape == (env.num_agents, 2)
    assert not bool(done)
    assert "success_rate" in info
    assert next_graph.nodes.shape == graph.nodes.shape


def test_dgppo_and_compositional_local_update_smoke():
    for env_id in ("CamarCorridor", "CamarDiffDriveRandomGrid"):
        env = make_env(env_id=env_id, num_agents=3, max_step=32)
        for algo_name in ("dgppo", "compositional_local_dgppo"):
            algo = make_algo(
                algo=algo_name,
                env=env,
                node_dim=env.node_dim,
                edge_dim=env.edge_dim,
                state_dim=env.state_dim,
                action_dim=env.action_dim,
                n_agents=env.num_agents,
                batch_size=64,
                rnn_step=16,
                alpha=10.0,
                seed=0,
                train_steps=10,
            )
            keys = jr.split(jr.PRNGKey(1), 2)
            rollouts = algo.collect(algo.params, keys)
            info = algo.update(rollouts, step=0)
            assert info
            for name, val in info.items():
                arr = np.asarray(val)
                assert np.isfinite(arr).all(), f"Non-finite metric {algo_name}/{env_id}/{name}: {arr}"


def test_render_video_gif():
    env = make_env(env_id="CamarCorridor", num_agents=3, max_step=16)
    algo = make_algo(
        algo="compositional_local_dgppo",
        env=env,
        node_dim=env.node_dim,
        edge_dim=env.edge_dim,
        state_dim=env.state_dim,
        action_dim=env.action_dim,
        n_agents=env.num_agents,
        batch_size=16,
        rnn_step=16,
        seed=0,
        train_steps=10,
    )
    rollout = test_rollout(
        env,
        lambda g, r: algo.act(g, r, params=algo.params),
        algo.init_rnn_state,
        jr.PRNGKey(3),
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        out_gif = pathlib.Path(tmpdir) / "camar_corridor.gif"
        env.render_video(rollout, out_gif, dpi=60)
        assert out_gif.is_file() and out_gif.stat().st_size > 0


if __name__ == "__main__":
    for fn in (
        test_registered_camar_envs_jit_and_vmap,
        test_signed_cost_matches_circular_geometry,
        test_random_grid_excludes_border_cost_and_embeds_ego_goal,
        test_native_obs_mode_and_heterogeneous_radii,
        test_dgppo_and_compositional_local_update_smoke,
        test_render_video_gif,
    ):
        print(f"Running {fn.__name__} ...")
        fn()
        print(f"  PASS {fn.__name__}")
    print("ALL CAMAR ADAPTER TESTS PASSED")
