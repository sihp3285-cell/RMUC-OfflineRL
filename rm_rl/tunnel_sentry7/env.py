"""Tunnel-Capable Folding Omni Sentry (`2773 S27-T`) + Asymmetric Range (7m/10m/14m) Arena Env.

Runs strictly inside isolated `arena_ref/arena-tunnel-sentry-1.0.0/app`, keeping frozen
`arena-specialist7-1.0.0` (`2772`) completely untouched.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from rm_rl.ally_coord7.features import SpatialTelemetryTracker, extract_coord_context
from rm_rl.continuous.env import Executor, sentry
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.geometry import Geometry
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_tasks.common import patch_search
from rm_rl.continuous_tasks.env import Env as BaseEnv
from rm_rl.league_v2.pool import resolve_strategy_path
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.realism_eval7.perturbations import SentryChassisPerturbation
from rm_rl.specialist7.boundary import Boundary
from rm_rl.specialist7.weapons import certify as certify_7m, install as install_7m
from rm_rl.tactical_diversity7.features import CANONICAL_OWN_CENTRAL, extract_tactical_context
from rm_rl.waypoint.protocol27 import value
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from rm_rl.waypoint.research_run import CheckedRunner
from scripts.arena.probe_sim_fidelity_asymmetric import ROLE_RANGE_M, install_asymmetric_weapon_gate

from .corridor import project_multi_route_goal
from .runtime import TUNNEL_RUNTIME, reset_tunnel_caches, setup_tunnel_runtime
from .tunnel_planner import TunnelPlanner, install_tunnel_folding_drive


def make_tunnel_config(base_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return a clean config copy pointed at `arena-tunnel-sentry-1.0.0` with slot 7 = `2773`."""
    cfg = dict(base_cfg)
    cfg["app"] = str(TUNNEL_RUNTIME)
    lineup = dict(cfg.get("lineup", {}))
    lineup["7"] = 2773
    cfg["lineup"] = lineup
    return cfg


def project_tunnel_safe_goal(origin: np.ndarray | None, raw_goal: np.ndarray, planner=None) -> np.ndarray:
    """Legacy wing routing for existing runs. New callers can opt into deck routing."""
    return project_multi_route_goal(origin, raw_goal, planner, keep_central_deck=False)


class TunnelAsymmetricArena(BaseEnv):
    """Full RMUC 2027 match env with `2773 S27-T` Folding Omni Sentry + Asymmetric Weapon Ranges."""

    def __init__(
        self,
        c: dict[str, Any],
        *,
        chassis_perturb: bool = False,
        ally_path: str | None = None,
        asymmetric_range: bool = True,
    ):
        cfg = make_tunnel_config(c)
        setup_tunnel_runtime(cfg)
        from rmuc_arena.engine import arena_map

        self.c = cfg
        self.match = None
        self.guard = Geometry(arena_map("rmuc2027"))
        self.chassis_perturb = bool(chassis_perturb)
        self.ally_path = ally_path
        self.asymmetric_range = bool(asymmetric_range)

    def fresh_strategies(self):
        reset_tunnel_caches()
        sdk = str(Path(self.c["app"]) / "rmuc_arena")
        self.executors = {side: Executor(self.c["baseline"], sdk, side) for side in ("red", "blue")}
        for side, executor in self.executors.items():
            patch_search(executor.module, self.c["local_search_rad_s"])
            install_tunnel_folding_drive(executor.module, side)
            install_7m(executor.module)  # Our Sentry strictly certified at real 7.0m!

        paths = sorted(set([self.c["baseline"], *self.c["opponents"].values()]))
        if self.ally_path:
            paths = sorted(set([*paths, self.ally_path]))
        from . import action_audit
        profiles = {p: action_audit.profile(p) for p in paths}
        self.runners = {p: CheckedRunner(p, sdk) for p in paths}
        for path, runner in self.runners.items():
            if profiles[path] == "stock_case":
                continue  # isolated case worker only, stock opponent
            if profiles[path] == "action":
                if not self.asymmetric_range:
                    raise ValueError("Official example requires asymmetric audit")
                action_audit.install(runner, ROLE_RANGE_M)
                continue
            if self.asymmetric_range:
                install_asymmetric_weapon_gate(runner.module, ROLE_RANGE_M)
            else:
                install_7m(runner.module)

    def reset(self, seed, side, phase="full", **kwargs):
        self.fresh_strategies()
        self.native_stats = Counter()
        self.native_events = []
        self.native_trace = []
        self.keep_native_trace = False
        self.last_native_state = None
        # A scheduled ally takes precedence over native.one's baseline default.
        if self.ally_path:
            kwargs["teammate"] = self.ally_path
        row = super().reset(seed, side, phase, **kwargs)
        if self.ally_path:
            loaded = Path(self.ally.module.__file__).resolve()
            if loaded != Path(self.ally_path).resolve():
                raise RuntimeError(f"Scheduled ally {self.ally_path}, loaded {loaded}")
        if self.chassis_perturb:
            pert = SentryChassisPerturbation(side=side, seed=seed, speed_scale=0.86, lag_alpha=0.60)
            self.executor.module.drive = pert.wrap_drive(self.executor.module.drive)
        self.command = Boundary(self.c["hysteresis"], self.c["boundary"])
        self.planner = TunnelPlanner(self.guard, side, body=2773)
        return self.observation()

    def raw_commands(self):
        return super()._commands()

    def _commands(self):
        result = self.raw_commands()
        own = result[self.side]
        certify_7m(self.executor.module, self.frame, {"7": own["7"]}, self.side)
        if not self.asymmetric_range:
            foe = result[self.other]
            certify_7m(self.ally.module, self.frame, {k: v for k, v in own.items() if str(k) != "7"}, self.side)
            certify_7m(self.enemy.module, self.frame, foe, self.other)
        r = sentry(self.frame, self.side)
        dt = 0.1
        cmd = own["7"]
        self.native_stats["weak_alive_s"] += dt * bool(r["alive"] and r["weak"])
        self.native_stats["weak_armed_s"] += dt * bool(r["alive"] and r["weak"] and r["ammo"] > 0)
        self.native_stats["empty_ammo_alive_s"] += dt * bool(r["alive"] and r["ammo"] == 0)
        self.native_stats["fire_requests"] += bool(cmd.get("fire"))
        self.native_stats["folded_s"] += dt * bool(float(r.get("transform_progress", 0.0)) >= 0.95)
        if float(r.get("cooling_multiplier", 1.0)) >= 2.0 and float(r.get("transform_progress", 0.0)) < 0.5:
            self.native_stats["boosted_cooling_s"] += dt
        if cmd.get("fire") and r["weak"]:
            raise AssertionError("Weak sentry requested fire")
        state = (r["alive"], r["weak"])
        if state != self.last_native_state:
            self.native_events.append(
                dict(time=self.frame["time"], alive=r["alive"], weak=r["weak"], hp=r["hp"], ammo=r["ammo"], damage=r["damage"])
            )
            self.last_native_state = state
        if self.keep_native_trace:
            self.native_trace.append(
                dict(
                    time=self.frame["time"],
                    alive=r["alive"],
                    weak=r["weak"],
                    hp=r["hp"],
                    ammo=r["ammo"],
                    heat=r["heat"],
                    damage=r["damage"],
                    fire=bool(cmd.get("fire")),
                    can_fire=bool(self.executor.module.can_fire(r)),
                    transform_progress=float(r.get("transform_progress", 0.0)),
                    cooling_multiplier=float(r.get("cooling_multiplier", 1.0)),
                    selection=self.executor.module._specialist7_weapon_audit["recent"].get(r["id"]),
                    own_base_hp=self.frame["bases"][self.side]["hp"],
                    enemy_base_hp=self.frame["bases"][self.other]["hp"],
                    own_control=self.frame["teams"][self.side]["control"],
                    enemy_control=self.frame["teams"][self.other]["control"],
                )
            )
        return result

    def _motion_recorder(self, frame, commands=None):
        """Snapshot one endpoint in raw arena coordinates, without another engine read."""
        robot = sentry(frame, self.side)
        endpoint = dict(time=frame["time"], xy=[robot["x"], robot["y"]],
                        alive=robot["alive"], contact=deepcopy(robot.get("contact", "unknown")))
        if commands is None:
            return {"after": endpoint}
        cmd = commands[self.side]["7"]
        return {"before": endpoint, "command": {
            key: deepcopy(cmd.get(key)) for key in ("move", "brake", "transform")
        }}

    def step(self, goal, trace=False):
        active = localization(self.features) is not None and value(self.features, "ally.7.alive") != 0
        # Execution guard only. Do not add posture to the policy observation.
        robot = sentry(self.frame, self.side)
        self.command.active_2773 = bool(active and robot.get("model_slot") == 2773 and robot.get("alive"))
        self.command.folded_2773 = bool(active and robot.get("model_slot") == 2773
                                       and robot.get("alive") and robot.get("transform_progress", 0.) >= .99)
        row = super().step(goal, trace=trace)
        row["action_active"] = active
        row["decision_active"] = localization(self.features) is not None and value(self.features, "ally.7.alive") != 0
        if trace:
            row["trace"]["native_audit"] = self.native_trace[-1] if self.native_trace else None
            for group in row["trace"].get("motion_groups", []):
                group["displacement_m"] = math.dist(group["before"]["xy"], group["after"]["xy"])
        return row

    def summary(self):
        s = super().summary()
        s.update(
            folded_s=round(float(self.native_stats.get("folded_s", 0.0)), 2),
            weapon_audit=dict(self.executor.module._specialist7_weapon_audit["counts"]),
        )
        for role, runner in (("ally", self.ally), ("enemy", self.enemy)):
            if hasattr(runner, "action_counts"):
                s[role + "_action_audit"] = dict(runner.action_counts)
        return s
