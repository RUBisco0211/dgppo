"""Ready-to-use 2D CAMAR scenarios adapted for DGPPO and CompositionalLocalDGPPO."""

from __future__ import annotations

from typing import Optional

from camar.dynamics import DiffDriveDynamic, HolonomicDynamic
from camar.environment import Camar
from camar.maps import random_grid, string_grid

from dgppo.env.camar.base import CamarEnv


_CORRIDOR_MAP_STR = """
...#######...
...#######...
...###.###...
.............
...###.###...
...#######...
...#######...
"""

_CORRIDOR_FREE_POS_STR = """
...#######...
...#######...
...#######...
...#######...
...#######...
...#######...
...#######...
"""

_CROSSROADS_MAP_STR = """
###.....###
###.....###
###.....###
...##.##...
...##.##...
...........
...##.##...
...##.##...
###.....###
###.....###
###.....###
"""

_CROSSROADS_FREE_POS_STR = """
###.....###
###.....###
###.....###
...#####...
...#####...
...#####...
...#####...
...#####...
###.....###
###.....###
###.....###
"""


class CamarRandomGrid(CamarEnv):
    """2D Holonomic CAMAR random_grid obstacle-avoidance & goal-reaching task.

    Uses `HolonomicDynamic(accel=15.0, damping=0.25, dt=0.01)` with
    `frameskip=2` (`step_dt=0.03`, matching local MPE/LiDAR so `alpha*dt=0.30`
    at default `alpha=10.0` and steady-state speed is `0.60` units/s across a
    `1.5 x 1.5` 6x6 grid with 3 random obstacle blocks).
    """

    PARAMS = {
        **CamarEnv.PARAMS,
        "num_rows": 6,
        "num_cols": 6,
        "obstacle_density": 0.10,
        "grain_factor": 3,
        "obstacle_size": 0.25,
        "accel": 15.0,
        "frameskip": 2,
        "comm_radius": 0.5,
        "top_k_obs": 4,
        "cost_include_border": False,
        "default_area_size": 1.5,
    }

    def __init__(
        self,
        num_agents: int,
        area_size: Optional[float] = None,
        max_step: int = 128,
        dt: Optional[float] = None,
        params: Optional[dict] = None,
    ):
        cfg = dict(self.PARAMS)
        if params is not None:
            cfg.update(params)

        obstacle_density = float(cfg["obstacle_density"])
        num_rows = int(cfg["num_rows"])
        num_cols = int(cfg["num_cols"])

        # Ensure sufficient free cells for larger agent counts.
        min_free = num_agents + 2
        while num_rows * num_cols - int(obstacle_density * num_rows * num_cols) < min_free:
            num_rows += 1
            num_cols += 1

        obstacle_size = float(cfg["obstacle_size"])
        if area_size is not None:
            obstacle_size = float(area_size) / max(num_rows, num_cols)

        map_gen = random_grid(
            num_rows=num_rows,
            num_cols=num_cols,
            obstacle_density=obstacle_density,
            num_agents=num_agents,
            grain_factor=int(cfg["grain_factor"]),
            obstacle_size=obstacle_size,
        )
        dynamic = HolonomicDynamic(
            accel=float(cfg.get("accel", 5.0)),
            max_speed=float(cfg.get("max_speed", 6.0)),
            damping=float(cfg.get("damping", 0.25)),
            mass=float(cfg.get("mass", 1.0)),
            dt=float(cfg.get("camar_dt", 0.01)),
        )
        camar_env = Camar(
            map_generator=map_gen,
            dynamic=dynamic,
            window=float(cfg["window"]),
            max_steps=int(max_step),
            frameskip=int(cfg["frameskip"]),
            max_obs=int(cfg["max_obs"]),
            pos_shaping_factor=float(cfg["pos_shaping_factor"]),
            contact_force=float(cfg["contact_force"]),
            contact_margin=float(cfg["contact_margin"]),
        )
        super().__init__(camar_env=camar_env, max_step=max_step, params=cfg)


class CamarCorridor(CamarEnv):
    """2D narrow corridor with central passing bays (yielding & deadlock benchmark).

    Corridor opening width is 0.10 units with `agent_rad=0.03` (diameter 0.06):
    one agent passes cleanly with 0.02 margin on each side, while two opposing
    agents cannot pass side-by-side without yielding into the passing bays or rooms.
    """

    PARAMS = {
        **CamarEnv.PARAMS,
        "landmark_rad": 0.05,
        "agent_rad": 0.03,
        "frameskip": 7,
        "comm_radius": 0.5,
        "top_k_obs": 8,
        "default_area_size": 1.5,
    }

    def __init__(
        self,
        num_agents: int,
        area_size: Optional[float] = None,
        max_step: int = 128,
        dt: Optional[float] = None,
        params: Optional[dict] = None,
    ):
        cfg = dict(self.PARAMS)
        if params is not None:
            cfg.update(params)

        agent_rad = float(cfg["agent_rad"])
        map_gen = string_grid(
            map_str=_CORRIDOR_MAP_STR,
            free_pos_str=_CORRIDOR_FREE_POS_STR,
            num_agents=num_agents,
            random_agents=True,
            random_goals=True,
            add_border=True,
            landmark_rad=float(cfg["landmark_rad"]),
            agent_rad_range=(agent_rad, agent_rad),
        )
        dynamic = HolonomicDynamic(
            accel=float(cfg.get("accel", 5.0)),
            max_speed=float(cfg.get("max_speed", 6.0)),
            damping=float(cfg.get("damping", 0.25)),
            mass=float(cfg.get("mass", 1.0)),
            dt=float(cfg.get("camar_dt", 0.01)),
        )
        camar_env = Camar(
            map_generator=map_gen,
            dynamic=dynamic,
            window=float(cfg["window"]),
            max_steps=int(max_step),
            frameskip=int(cfg["frameskip"]),
            max_obs=int(cfg["max_obs"]),
            pos_shaping_factor=float(cfg["pos_shaping_factor"]),
            contact_force=float(cfg["contact_force"]),
            contact_margin=float(cfg["contact_margin"]),
        )
        super().__init__(camar_env=camar_env, max_step=max_step, params=cfg)


class CamarCrossroads(CamarEnv):
    """2D 4-way corridor intersection with a shared bottleneck crossing."""

    PARAMS = {
        **CamarEnv.PARAMS,
        "landmark_rad": 0.05,
        "agent_rad": 0.03,
        "frameskip": 7,
        "comm_radius": 0.5,
        "top_k_obs": 8,
        "default_area_size": 1.3,
    }

    def __init__(
        self,
        num_agents: int,
        area_size: Optional[float] = None,
        max_step: int = 128,
        dt: Optional[float] = None,
        params: Optional[dict] = None,
    ):
        cfg = dict(self.PARAMS)
        if params is not None:
            cfg.update(params)

        agent_rad = float(cfg["agent_rad"])
        map_gen = string_grid(
            map_str=_CROSSROADS_MAP_STR,
            free_pos_str=_CROSSROADS_FREE_POS_STR,
            num_agents=num_agents,
            random_agents=True,
            random_goals=True,
            add_border=True,
            landmark_rad=float(cfg["landmark_rad"]),
            agent_rad_range=(agent_rad, agent_rad),
        )
        dynamic = HolonomicDynamic(
            accel=float(cfg.get("accel", 5.0)),
            max_speed=float(cfg.get("max_speed", 6.0)),
            damping=float(cfg.get("damping", 0.25)),
            mass=float(cfg.get("mass", 1.0)),
            dt=float(cfg.get("camar_dt", 0.01)),
        )
        camar_env = Camar(
            map_generator=map_gen,
            dynamic=dynamic,
            window=float(cfg["window"]),
            max_steps=int(max_step),
            frameskip=int(cfg["frameskip"]),
            max_obs=int(cfg["max_obs"]),
            pos_shaping_factor=float(cfg["pos_shaping_factor"]),
            contact_force=float(cfg["contact_force"]),
            contact_margin=float(cfg["contact_margin"]),
        )
        super().__init__(camar_env=camar_env, max_step=max_step, params=cfg)


class CamarDiffDriveRandomGrid(CamarEnv):
    """2D non-holonomic DiffDriveDynamic CAMAR random_grid benchmark."""

    PARAMS = {
        **CamarEnv.PARAMS,
        "num_rows": 6,
        "num_cols": 6,
        "obstacle_density": 0.15,
        "grain_factor": 3,
        "obstacle_size": 0.30,
        "frameskip": 4,
        "comm_radius": 0.6,
        "top_k_obs": 8,
        "cost_include_border": False,
        "default_area_size": 1.8,
    }

    def __init__(
        self,
        num_agents: int,
        area_size: Optional[float] = None,
        max_step: int = 128,
        dt: Optional[float] = None,
        params: Optional[dict] = None,
    ):
        cfg = dict(self.PARAMS)
        if params is not None:
            cfg.update(params)

        obstacle_density = float(cfg["obstacle_density"])
        num_rows = int(cfg["num_rows"])
        num_cols = int(cfg["num_cols"])

        min_free = num_agents + 2
        while num_rows * num_cols - int(obstacle_density * num_rows * num_cols) < min_free:
            num_rows += 1
            num_cols += 1

        obstacle_size = float(cfg["obstacle_size"])
        if area_size is not None:
            obstacle_size = float(area_size) / max(num_rows, num_cols)

        map_gen = random_grid(
            num_rows=num_rows,
            num_cols=num_cols,
            obstacle_density=obstacle_density,
            num_agents=num_agents,
            grain_factor=int(cfg["grain_factor"]),
            obstacle_size=obstacle_size,
        )
        dynamic = DiffDriveDynamic(
            linear_speed_max=float(cfg.get("linear_speed_max", 1.0)),
            linear_speed_min=float(cfg.get("linear_speed_min", -1.0)),
            angular_speed_max=float(cfg.get("angular_speed_max", 2.0)),
            angular_speed_min=float(cfg.get("angular_speed_min", -2.0)),
            mass=float(cfg.get("mass", 1.0)),
            dt=float(cfg.get("camar_dt", 0.01)),
        )
        camar_env = Camar(
            map_generator=map_gen,
            dynamic=dynamic,
            window=float(cfg["window"]),
            max_steps=int(max_step),
            frameskip=int(cfg["frameskip"]),
            max_obs=int(cfg["max_obs"]),
            pos_shaping_factor=float(cfg["pos_shaping_factor"]),
            contact_force=float(cfg["contact_force"]),
            contact_margin=float(cfg["contact_margin"]),
        )
        super().__init__(camar_env=camar_env, max_step=max_step, params=cfg)
