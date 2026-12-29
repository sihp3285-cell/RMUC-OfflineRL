"""Audited Arena 2027 controller for `AllyAwareMDNPolicy` (`ally_coord_mdn7_v1`).

Inherits `StableController`'s verified link-degradation guard, progress monitor, and supply/return
recovery supervisor; adds per-episode `SpatialTelemetryTracker` and `build_obs374` inference.
"""
from __future__ import annotations

from collections import Counter
import math
from pathlib import Path

import numpy as np
import torch

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.model import decode
from rm_rl.goal_contract7.task import Task
from rm_rl.radar_stability.policy import StableController
from rm_rl.recovery_supervisor7.boundary import Boundary
from rm_rl.recovery_supervisor7.tasks import ReturnTask, SupplyTask
from rm_rl.tactical_diversity7.features import BASE_DIM, CANONICAL_SUPPLY, extract_tactical_context
from rm_rl.tactical_diversity7.supervisor import choose_segmented_retreat_waypoint
from rm_rl.waypoint.protocol27 import FIELD_INDEX

from .features import SpatialTelemetryTracker, build_obs374
from .model import decode_action, load_ally_mdn_ckpt


def safe_route_waypoint(planner, origin: np.ndarray, raw_goal: np.ndarray, lookahead_m: float = 3.2) -> np.ndarray:
    """Convert any raw 2D coordinate into a roof-safe, non-self-looping corridor waypoint."""
    dest = np.asarray(raw_goal, dtype=np.float64)
    if planner.safe.valid(dest) and planner.segment(origin, dest):
        return np.asarray(dest, dtype=np.float32)
    if not planner.safe.valid(dest):
        idx = planner.nearest(dest)
        if idx is None:
            idx = int(np.argmin(((planner.points - dest) ** 2).sum(1)))
        dest = planner.points[idx]
    rt = planner.route(origin, dest)
    if rt is None or len(rt) < 2:
        return np.asarray(dest, dtype=np.float32)
    chosen = None
    for p in rt[1:]:
        d = math.dist(origin, p)
        if d > lookahead_m:
            break
        if d >= 1.1 and planner.segment(origin, p, True):
            chosen = p
    if chosen is None:
        acc = 0.0
        for k in range(1, len(rt)):
            acc += math.dist(rt[k - 1], rt[k])
            if acc >= min(2.4, lookahead_m):
                chosen = rt[k]
                break
    return np.asarray(chosen if chosen is not None else rt[-1], dtype=np.float32)


def _segment_hits_central_kerb(origin: np.ndarray, goal: np.ndarray) -> bool:
    """Return True if straight line origin->goal crosses the central highland kerb box."""
    for t in (0.2, 0.35, 0.5, 0.65, 0.8):
        px = float(origin[0] + t * (goal[0] - origin[0]))
        py = float(origin[1] + t * (goal[1] - origin[1]))
        if 10.6 <= px <= 17.4 and 4.6 <= py <= 10.2:
            return True
    return False


def project_corridor_safe_goal(
    origin: np.ndarray | None,
    raw_goal: np.ndarray,
    planner=None,
) -> np.ndarray:
    """Deterministically project chase goals out of the top-left deadzone and central highland kerb.

    Prevents Arena's `_chapter4_navigate` from detouring tall sentry bodies backwards into
    `(5.0, 13.0)` or jamming on ramp kerbs while preserving clean open-wing forward pressing
    along physically verified upper (`y=10.55`) and lower (`y=3.60`) corridors.
    """
    gx = float(np.clip(raw_goal[0], 1.2, 26.8))
    gy = float(np.clip(raw_goal[1], 0.8, 14.2))

    # 1. Never drive into the top-left low-roof deadzone during combat/chase
    if gx < 10.8 and gy > 11.1:
        gy = 10.75

    # 2. Exclude central highland obstacle/kerb box -> snap to nearest open wing corridor
    if 10.6 <= gx <= 17.4 and 4.6 <= gy <= 10.2:
        go_upper = gy >= 7.5 or (origin is not None and float(origin[1]) >= 8.5 and gy >= 6.4)
        gy = 10.55 if go_upper else 3.60
        gx = float(np.clip(gx, 9.8, 18.2))

    # 3. Staged wing entry when crossing from own left side across central highland
    if origin is not None and float(origin[0]) < 9.4 and gx > 12.6:
        cand = np.array([gx, gy], dtype=np.float32)
        if _segment_hits_central_kerb(origin, cand):
            go_upper = gy >= 7.5
            gx, gy = 10.2, (10.55 if go_upper else 3.60)

    out = np.array([gx, gy], dtype=np.float32)
    if planner is not None and not planner.safe.valid(out):
        # Snap to nearest safe grid point that ALSO stays outside top-left deadzone & central kerb
        pts = planner.points
        mask = (~((pts[:, 0] < 10.8) & (pts[:, 1] > 11.1))) & (
            ~((pts[:, 0] >= 10.6) & (pts[:, 0] <= 17.4) & (pts[:, 1] >= 4.6) & (pts[:, 1] <= 10.2))
        )
        valid_pts = pts[mask] if np.any(mask) else pts
        idx = int(np.argmin(((valid_pts - out.astype(np.float64)) ** 2).sum(1)))
        out = np.asarray(valid_pts[idx], dtype=np.float32)
    return out


class AllyCoordMDNController(StableController):
    """Single-network 4-mode Ally-Aware MDN controller with audited safety supervisor."""

    def __init__(
        self,
        c: dict,
        ckpt_path: str | Path,
        *,
        return_enabled: bool = True,
        route_enabled: bool = False,
        segmented_retreat: bool = True,
        mode_hold_ticks: int = 6,
        corridor_guard: bool = False,
    ):
        super().__init__(c, return_enabled=return_enabled, route_enabled=route_enabled)
        self.ckpt_path = str(Path(ckpt_path).resolve())
        self.mdn_model, self.mdn_payload = load_ally_mdn_ckpt(self.ckpt_path, device="cpu")
        self.segmented_retreat = bool(segmented_retreat)
        self.corridor_guard = bool(corridor_guard)
        self.coord_mode = self.mdn_payload.get("coord_mode", "relative")
        self.mode_hold_ticks = max(1, int(self.mdn_payload.get("mode_hold_ticks", mode_hold_ticks)))
        self.tracker = SpatialTelemetryTracker()
        self.mdn_h = torch.zeros(1, self.mdn_model.hidden, dtype=torch.float32)
        self.comp_tick_counts = Counter()
        self.segmented_retreat_ticks = 0
        self.roof_routed_ticks = 0
        self.last_mode_idx = 0
        self._mode_ticks_left = 0

    def reset_temporal_state(self):
        """Drop only the recurrent context and outstanding mode commitment."""
        self.mdn_h.zero_()
        self._mode_ticks_left = 0

    def reset(self):
        super().reset()
        self.tracker.reset()
        self.mdn_h = torch.zeros(1, self.mdn_model.hidden, dtype=torch.float32)
        self.comp_tick_counts = Counter()
        self.segmented_retreat_ticks = 0
        self.roof_routed_ticks = 0
        self.last_mode_idx = 0
        self._mode_ticks_left = 0

    def _base_predict(self, env, row, defense_goal=None):
        obs334 = np.asarray(row["obs"][:BASE_DIM], dtype=np.float32)
        now = float(env.frame["time"])
        recovering = self.demand.update(obs334, now)
        # Always advance telemetry tracker on monotonic time (purely from obs334)
        obs374 = build_obs374(obs334, tracker=self.tracker, now=now)
        if not row["decision_active"]:
            self.mdn_h.zero_()
            self.h["recovery"].zero_()
            self.previous_mode = None
            self.bridge = None
            self._mode_ticks_left = 0
            self.action_source = "inactive"
            return np.zeros(2, np.float32)

        tctx = extract_tactical_context(obs334)
        danger = tctx["enemy_ctrl"]

        if recovering:
            if self.bridge is not None:
                self.events.append({"time": now, "kind": "return_interrupted_by_resource_need"})
                self.bridge = None
            desired = "recovery"
        else:
            if self.demand.completed and self.return_enabled and danger:
                self.bridge = ReturnTask(env.planner, now, obs334)
                self.events.append({"time": now, "kind": "return_started"})
            if self.bridge is not None:
                self.bridge.update(obs334, now)
                if self.bridge.phase in ("failed", "complete"):
                    self.events.append({"time": now, "kind": "return_" + self.bridge.phase, "reason": self.bridge.failure})
                    self.bridge = None
            desired = "return" if self.bridge is not None else "chase"

        entry = desired != self.previous_mode or row["rnn_reset"]
        if desired != self.mode:
            self.mode = desired
            self.switches += 1
            self.since = now
        if entry:
            if desired == "chase":
                self.mdn_h.zero_()
                self._mode_ticks_left = 0
            elif desired == "recovery":
                self.h["recovery"].zero_()
            self.task = (
                SupplyTask(env.planner, now, self.demand)
                if desired == "recovery"
                else self.bridge
                if desired == "return"
                else Task("chase", env.planner, now, 1e9, ())
            )
        self.previous_mode = desired
        self.task.update(obs334, now)

        if not isinstance(env.command, Boundary):
            previous = env.command
            env.command = Boundary(self.c, self.task, self.route_enabled)
            for name in ("filter", "raw", "rejected", "previous_xy", "previous_t"):
                setattr(env.command, name, getattr(previous, name))
        env.command.task = self.task

        origin = localization(obs334)
        if desired == "return":
            driver = "return_goal_rule"
            goal = self.task.goal
        elif desired == "recovery" and self.demand.ready:
            driver = "confirm_completion_hold"
            goal = self.task.goal
        elif desired == "recovery" and self.demand.ammunition_only:
            driver = "ammo_supply_rule"
            if self.segmented_retreat and origin is not None and self.task.goal is not None and math.dist(origin, self.task.goal) > 4.5:
                wp = choose_segmented_retreat_waypoint(env.planner, origin, self.task.goal, tctx["enemies"])
                goal = wp if wp is not None else self.task.goal
                self.segmented_retreat_ticks += 1
            else:
                goal = self.task.goal
        elif desired == "recovery":
            supply_target = self.task.goal if self.task.goal is not None else np.asarray(CANONICAL_SUPPLY, np.float32)
            if self.segmented_retreat and origin is not None and math.dist(origin, supply_target) > 4.5:
                driver = "segmented_far_retreat"
                wp = choose_segmented_retreat_waypoint(env.planner, origin, supply_target, tctx["enemies"])
                goal = wp if wp is not None else supply_target
                self.segmented_retreat_ticks += 1
            else:
                driver = "recovery_network"
                if driver != self.previous_driver:
                    self.h["recovery"].zero_()
                inp = np.concatenate([obs334, self.task.vector()]).astype(np.float32)
                with torch.no_grad():
                    dist, _, self.h["recovery"] = self.models["recovery"](torch.from_numpy(inp)[None, None], self.h["recovery"])
                goal = decode(dist.mean[0, 0].numpy(), inp)
        else:
            driver = "chase_network"
            with torch.no_grad():
                x = torch.as_tensor(obs374, dtype=torch.float32)[None, None]
                starts = torch.tensor([[float(row["rnn_reset"])]])
                pi_l, mu, lstd, _, self.mdn_h = self.mdn_model.forward_mdn(x, self.mdn_h, starts=starts)
                from .options import early_stop
                if (row.get("rnn_reset") or self._mode_ticks_left <= 0 or early_stop(
                        self.mdn_model, x, self.last_mode_idx, self._mode_ticks_left, self.mode_hold_ticks)):
                    comp_idx = int(pi_l[0, 0].argmax(-1).item())
                    self.last_mode_idx = comp_idx
                    self._mode_ticks_left = self.mode_hold_ticks
                else:
                    comp_idx = self.last_mode_idx
                self._mode_ticks_left -= 1
                action = mu[0, 0, comp_idx]
                raw_goal = decode_action(action.numpy(), obs334, self.coord_mode)
            self.comp_tick_counts[f"mode_{comp_idx}"] += 1

            # Direct native Arena `_chapter4_navigate` execution (avoiding 0.4m grid wall-traps at x=8.2, y=12.2)
            # When corridor_guard=True, deterministically exclude central highland kerb & top-left deadzone.
            if self.corridor_guard:
                goal = project_corridor_safe_goal(origin, raw_goal, getattr(env, "planner", None))
                if not np.allclose(goal, raw_goal, atol=1e-2):
                    self.roof_routed_ticks += 1
            else:
                goal = raw_goal

        self.previous_driver = driver
        self.action_source = driver
        if goal is None:
            return np.zeros(2, np.float32) if origin is None else np.asarray(origin, np.float32)
        return np.asarray(goal, np.float32)

    def predict(self, env, row, defense_goal=None):
        obs = row["obs"]
        now = float(env.frame["time"])
        command = env.command
        previous = command.filter.current
        if any(command.last.get(k) for k in ("route_unavailable", "unresolved", "task_failed")):
            previous = None

        self.link_mode = self.link.update(obs, now, row["decision_active"])
        if self.link_mode == "stop":
            self._base_predict(env, {**row, "decision_active": False}, defense_goal)
            self.previous_driver = None
            self.last_trusted_chase_s = None
            self.output_mode = "no_coordinate"
            self.progress.suspend()
            return None

        goal = self._base_predict(env, row, defense_goal)
        chase = self.action_source == "chase_network"
        if self.link_mode != "normal":
            self.progress.suspend()
            if not chase and self.task and self.task.goal is not None and self.task.phase != "failed":
                self.last_trusted_chase_s = None
                self.output_mode = "confirmed_task"
                return self._replace_goal(env, self.task.goal)
            self.previous_driver = None
            current = env.command.filter.current
            rejected = any(env.command.last.get(flag) for flag in ("route_unavailable", "unresolved", "task_failed"))
            if (
                chase
                and current is not None
                and not rejected
                and self.last_trusted_chase_s is not None
                and now - self.last_trusted_chase_s <= 1.0 + 1e-6
            ):
                self.output_mode = "bridge_one_tick"
                return current.copy()
            self.last_trusted_chase_s = None
            origin = localization(obs)
            if origin is not None and env.planner.safe.valid(origin):
                self.output_mode = "hold_position"
                return self._replace_goal(env, origin)
            self.output_mode = "no_coordinate"
            return None

        self.last_trusted_chase_s = now if chase else None
        self.output_mode = "original"
        if goal is None or not chase:
            self.progress.suspend()
            return goal

        age = float(obs[3 * FIELD_INDEX["ally.7.x"] + 2]) * 5.0
        if age > 1.25:
            self.progress.suspend()
            return goal
        origin = localization(obs)
        replacement = self.progress.update(origin, now - age, now, previous, goal, env.planner)
        if replacement is None:
            return goal
        self.last_trusted_chase_s = None
        self.previous_driver = None
        if self.progress.state == "hold_after_exhaustion":
            self.output_mode = "released_after_exhaustion"
            return None
        self.output_mode = self.progress.state
        if not env.planner.safe.valid(replacement) or not env.planner.segment(origin, replacement, True):
            return None
        return self._replace_goal(env, np.asarray(replacement, np.float32))

    def audit(self) -> dict:
        base = super().audit() if hasattr(super(), "audit") else {}
        return {
            **base,
            "comp_tick_counts": dict(self.comp_tick_counts),
            "segmented_retreat_ticks": int(self.segmented_retreat_ticks),
            "roof_routed_ticks": int(self.roof_routed_ticks),
        }
