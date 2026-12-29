"""Execution-layer Arena 2027 Controller driven strictly by `TaskArbitrator` (Seven Design Principles)."""
from __future__ import annotations

from collections import Counter
from functools import partial
import math
from pathlib import Path
import numpy as np

from rm_rl.ally_coord7.controller import AllyCoordMDNController, project_corridor_safe_goal
from rm_rl.ally_coord7.features import SpatialTelemetryTracker, extract_coord_context
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_tasks.common import ROOT
from rm_rl.radar_stability.policy import StableController
from rm_rl.recovery_supervisor7.resources import ResourceDemand
from rm_rl.tactical_diversity7.features import CANONICAL_OWN_CENTRAL, extract_tactical_context
from rm_rl.tactical_mdn7.pretrained_mdn import PretrainedMDNController
from rm_rl.waypoint.protocol27 import FIELD_INDEX

from .arbitrator import TaskArbitrator
from .candidates import build_candidates_and_events, depth_hp_threshold
from .memory import DecisionMemory
from .types import TaskState
from .utility import UtilityConfig

DEFAULT_MDN_V4_BEST = ROOT / "rm_runs/tactical_mdn7_v4_pretrained_ppo_20261218/pretrained_mdn_best.pt"
DEFAULT_MDN_V4_FINAL = ROOT / "rm_runs/tactical_mdn7_v4_pretrained_ppo_20261218/pretrained_mdn_final.pt"
DEFAULT_ALLY_V2_S25K = ROOT / "rm_runs/ally_coord7_v2_notrap_35k_20261222/ally_coord_step25088.pt"
DEFAULT_ALLY_V2_FINAL = ROOT / "rm_runs/ally_coord7_v2_notrap_35k_20261222/ally_coord_final.pt"
DEFAULT_ALLY_V3_BEST = ROOT / "rm_runs/ally_coord7_v3_clean_28k_20261222/ally_coord_step25088.pt"
DEFAULT_ALLY_V3_FINAL = ROOT / "rm_runs/ally_coord7_v3_clean_28k_20261222/ally_coord_final.pt"
DEFAULT_FORWARD_CORE_BEST = ROOT / "rm_runs/forward_core7_v1_32k_20261222/forward_core_best.pt"
DEFAULT_FORWARD_CORE_FINAL = ROOT / "rm_runs/forward_core7_v1_32k_20261222/forward_core_final.pt"

DEFAULT_UTILITY_CFG = {
    "time_weight": 1.0,
    "base_tol": 4.0,
    "switch_costs": {
        "default": 5.0,
        "hold_anchor_8192->sim2real_mdn_v4": 7.0,
        "hold_anchor_8192->break_turtle_v4": 7.0,
        "hold_anchor_8192->defend_central_lock": 8.0,
        "hold_anchor_8192->coordinated_forward_press": 6.0,
        "hold_anchor_8192->anti_pocket_reposition": 6.0,
        "sim2real_mdn_v4->hold_anchor_8192": 2.0,
        "break_turtle_v4->hold_anchor_8192": 2.0,
        "coordinated_forward_press->hold_anchor_8192": 3.0,
        "anti_pocket_reposition->hold_anchor_8192": 2.5,
    },
    "engage_interrupt_cost": 18.0,
    "ping_pong_cost": 12.0,
    "failure_weight": 0.55,
    "decay_s": 25.0,
    "no_progress_s": 12.0,
}

ABLATION_GROUPS = {
    "A_greedy": dict(enable_hysteresis=False, enable_memory=False, enable_preempt_recheck=False, enable_opponent_memory=False, enable_ally_coord=False, strict_rusher_guard=False, unified_guard=False),
    "B_hysteresis": dict(enable_hysteresis=True, enable_memory=False, enable_preempt_recheck=False, enable_opponent_memory=False, enable_ally_coord=False, strict_rusher_guard=False, unified_guard=False),
    "C_memory": dict(enable_hysteresis=True, enable_memory=True, enable_preempt_recheck=False, enable_opponent_memory=False, enable_ally_coord=False, strict_rusher_guard=False, unified_guard=False),
    "D_full_7p": dict(enable_hysteresis=True, enable_memory=True, enable_preempt_recheck=True, enable_opponent_memory=True, enable_ally_coord=False, strict_rusher_guard=False, unified_guard=False),
    "D_full_7p_v2": dict(enable_hysteresis=True, enable_memory=True, enable_preempt_recheck=True, enable_opponent_memory=True, enable_ally_coord=True, strict_rusher_guard=False, unified_guard=False),
    "D_full_7p_v3": dict(enable_hysteresis=True, enable_memory=True, enable_preempt_recheck=True, enable_opponent_memory=True, enable_ally_coord=True, strict_rusher_guard=True, unified_guard=False, forward_core_mode=False),
    "D_full_7p_v4": dict(enable_hysteresis=True, enable_memory=True, enable_preempt_recheck=True, enable_opponent_memory=True, enable_ally_coord=True, strict_rusher_guard=True, unified_guard=True, forward_core_mode=False),
    "D_forward_core_7p": dict(enable_hysteresis=True, enable_memory=True, enable_preempt_recheck=True, enable_opponent_memory=True, enable_ally_coord=True, strict_rusher_guard=True, unified_guard=True, forward_core_mode=True),
}


class DecisionArchController:
    """Hierarchical Execution Adapter for `TaskArbitrator`.

    Strictly obeys Principle 1 (layer boundary):
    - TaskArbitrator owns all task selection, preemption, hysteresis, and memory;
    - This adapter only routes coordinates to the chosen executor, performs roof-safe
      waypoint bypass, and reports objective execution progress back to TaskArbitrator.
    """

    def __init__(
        self,
        config: dict,
        *,
        group: str = "D_full_7p",
        utility_cfg: dict | UtilityConfig | None = None,
        mdn_best_ckpt: str = str(DEFAULT_MDN_V4_BEST),
        mdn_final_ckpt: str = str(DEFAULT_MDN_V4_FINAL),
        ally_press_ckpt: str | None = None,
        ally_evade_ckpt: str | None = None,
        incumbent_ctrl=None,
        goal_projector=None,
        deep_x_m: float = 16.,
        deep_hp_enter: float | None = None,
        hp_enter_fn=None,
        ally_press_ctrl=None,
        ally_evade_ctrl=None,
        disable_legacy_mdn: bool = False,
        unstick_valid_fn=None,
        unstick_in_recovery: bool = False,
        recovery_stall_s: float = 6.0,
        stall_radius_m: float = 0.28,
        stall_delay_s: float = 4.5,
        unstick_escape_m: float = 0.70,
        unstick_hold_s: float = 2.8,
        disable_central_lock: bool = False,
        highland_evade_mode: bool | str = False,
    ):
        flags = ABLATION_GROUPS[group]
        self.group = group
        self.enable_opponent_memory = flags["enable_opponent_memory"]
        injected_ally = ally_press_ctrl is not None or ally_evade_ctrl is not None
        self.enable_ally_coord = flags.get("enable_ally_coord", False) or injected_ally
        self.disable_legacy_mdn = disable_legacy_mdn
        self.disable_central_lock = bool(disable_central_lock)
        if highland_evade_mode not in (False, True, "ambush", "ambush_only"):
            raise ValueError(f"unsupported highland_evade_mode: {highland_evade_mode!r}")
        self.highland_evade_mode = highland_evade_mode
        # Preserve historical ablations when all executors are constructed here.
        self._reset_on_handoff = disable_legacy_mdn or injected_ally or incumbent_ctrl is not None
        self.unstick_valid_fn = unstick_valid_fn
        self.unstick_in_recovery = unstick_in_recovery
        self.recovery_stall_s = float(recovery_stall_s)
        if stall_radius_m <= 0 or stall_delay_s <= 0 or unstick_escape_m <= 0 or unstick_hold_s <= 0:
            raise ValueError("stall_radius_m, stall_delay_s, unstick_escape_m, and unstick_hold_s must be positive")
        self.stall_radius_m = float(stall_radius_m)
        self.stall_delay_s = float(stall_delay_s)
        self.unstick_escape_m = float(unstick_escape_m)
        self.unstick_hold_s = float(unstick_hold_s)
        self._recovery_guard = False
        self.strict_rusher_guard = flags.get("strict_rusher_guard", False)
        self.unified_guard = flags.get("unified_guard", False)
        self.forward_core_mode = flags.get("forward_core_mode", False)
        self.memory = DecisionMemory()
        self.demand_monitor = ResourceDemand(**config.get("resource_demand", {}))
        cfg_obj = UtilityConfig.from_dict(utility_cfg or DEFAULT_UTILITY_CFG) if not isinstance(utility_cfg, UtilityConfig) else utility_cfg
        self.arbitrator = TaskArbitrator(
            cfg_obj,
            self.memory,
            enable_hysteresis=flags["enable_hysteresis"],
            enable_memory=flags["enable_memory"],
            enable_preempt_recheck=flags["enable_preempt_recheck"],
        )

        # Frozen lower-level executors (never modified!)
        # When unified_guard=True, ONLY `self.baseline` owns ReturnTask/Recovery (zero duplicate (9.4,11.0) loops!).
        sec_ret = not self.unified_guard
        self.baseline = (StableController(config, return_enabled=True, route_enabled=False)
                         if incumbent_ctrl is None else incumbent_ctrl)
        self.goal_projector = goal_projector
        self.hp_enter_fn = hp_enter_fn
        if hp_enter_fn is None and deep_hp_enter is not None:
            self.hp_enter_fn = partial(depth_hp_threshold, deep_x_m=deep_x_m,
                                       deep_hp_enter=deep_hp_enter)
        self.resource = getattr(self.baseline, "demand", None)
        if self.resource is None:
            self.resource = self.demand_monitor
        legacy_guard = self.unified_guard and goal_projector is None
        self.mdn_best = self.mdn_final = None
        if not disable_legacy_mdn:
            self.mdn_best = PretrainedMDNController(config, mdn_ckpt=mdn_best_ckpt, return_enabled=sec_ret, route_enabled=False)
            self.mdn_final = PretrainedMDNController(config, mdn_ckpt=mdn_final_ckpt, return_enabled=sec_ret, route_enabled=False)
        self.coord_tracker = SpatialTelemetryTracker() if self.enable_ally_coord else None
        if self.enable_ally_coord:
            if group == "D_forward_core_7p":
                p_ckpt = ally_press_ckpt or str(DEFAULT_FORWARD_CORE_BEST)
                e_ckpt = ally_evade_ckpt or str(DEFAULT_FORWARD_CORE_FINAL)
            else:
                use_v3 = group in ("D_full_7p_v3", "D_full_7p_v4")
                p_ckpt = ally_press_ckpt or str(DEFAULT_ALLY_V3_BEST if use_v3 else DEFAULT_ALLY_V2_S25K)
                e_ckpt = ally_evade_ckpt or str(DEFAULT_ALLY_V3_FINAL if use_v3 else DEFAULT_ALLY_V2_FINAL)
            def resolve(ctrl, checkpoint):
                if ctrl is not None:
                    return ctrl
                return AllyCoordMDNController(config, checkpoint, return_enabled=sec_ret,
                                              route_enabled=False, corridor_guard=legacy_guard)

            self.ally_press = resolve(ally_press_ctrl, p_ckpt)
            self.ally_evade = resolve(ally_evade_ctrl, e_ckpt)
        else:
            self.ally_press = None
            self.ally_evade = None
        self._active_ctrl = self.baseline

        # Lightweight pure-protocol signal trackers
        self.link_degraded_ema = 0.0
        self.idle_no_enemy_s = 0.0
        self.last_enemy_seen_t = 0.0
        self.last_now: float | None = None
        # Unified cross-executor stall/freeze unstick tracker (pure obs334)
        self._stall_anchor: np.ndarray | None = None
        self._stall_since: float | None = None
        self._unstick_goal: np.ndarray | None = None
        self._unstick_until: float = -1.0
        self._unstick_attempt: int = 0
        self.unstick_triggers: int = 0

        # Audit counters
        self.executor_ticks = Counter()
        self.decision_reasons = Counter()
        self.task_switches = 0
        self.preempt_count = 0
        self.expired_after_preempt = 0
        self.last_task_key = None
        self.recent_records: list[dict] = []
        self.mode = "chase"
        self.action_source = "baseline_8192"

    @property
    def task(self):
        return getattr(self._active_ctrl, "task", None)

    @property
    def events(self):
        return getattr(self.baseline, "events", [])

    @property
    def switches(self):
        return self.task_switches

    def _compute_active_progress(self, obs334: np.ndarray, origin: np.ndarray | None, env) -> dict:
        active = self.arbitrator.active
        if active is None:
            return {}
        kind = active.candidate.kind
        tctx = extract_tactical_context(obs334)
        n_close_7m = sum(1 for e in tctx["enemies"] if e[0] <= 7.2)

        if kind == "emergency_supply":
            return {
                "remaining_dist": float(math.dist(origin, [1.4, 13.0])) if origin is not None else None,
                "engaged_or_holding": bool(self.resource.ready),
                "goal_confirmed": not bool(self.resource.active),
                "route_ok": True,
            }
        if kind == "hold_anchor_8192":
            # In HOLD_ENGAGE whenever actively fighting within 7m (protects 513 DPM via engage_interrupt_cost!)
            return {
                "remaining_dist": float(math.dist(origin, [11.2, 2.2])) if origin is not None else None,
                "engaged_or_holding": bool(n_close_7m >= 1 or (origin is not None and math.dist(origin, [11.2, 2.2]) <= 2.5)),
                "goal_confirmed": False,
                "route_ok": True,
            }
        if kind == "defend_central_lock":
            rem = float(math.dist(origin, CANONICAL_OWN_CENTRAL)) if origin is not None else 6.0
            route_ok = not bool(env.command.last.get("route_unavailable")) if hasattr(env, "command") else True
            return {
                "remaining_dist": rem,
                "engaged_or_holding": rem <= 2.2,
                "goal_confirmed": (not tctx["enemy_ctrl"]) and rem <= 2.5,
                "route_ok": route_ok,
            }
        # sim2real_mdn_v4 / break_turtle_v4: bounded commitment hold
        return {
            "remaining_dist": None,
            "engaged_or_holding": True,
            "goal_confirmed": False,
            "route_ok": True,
        }

    def _clear_stall(self):
        self._stall_anchor = self._stall_since = self._unstick_goal = None
        self._unstick_until = -1.
        self._unstick_attempt = 0

    def _activate(self, next_ctrl):
        if next_ctrl is self._active_ctrl:
            return
        if self._reset_on_handoff:
            reset = getattr(next_ctrl, "reset_temporal_state", None)
            if callable(reset):
                reset()
            self._clear_stall()
        self._active_ctrl = next_ctrl

    def _apply_stall_unstick(
        self,
        origin: np.ndarray | None,
        goal: np.ndarray | None,
        now: float,
        n_close_7m: int,
        planner,
        *,
        recovery: bool = False,
    ) -> np.ndarray | None:
        """Cross-executor stall/freeze unstick guard using purely obs334 localization."""
        if recovery != self._recovery_guard:
            # A chase escape window cannot count as time stalled in recovery.
            self._clear_stall()
            self._recovery_guard = recovery
        if recovery and (not self.unstick_in_recovery or getattr(self.resource, "ready", False)
                         or origin is None or goal is None or planner is None
                         or math.dist(origin, goal) <= 1.8):
            self._clear_stall()
            return goal
        if origin is None or goal is None or planner is None:
            return goal
        if n_close_7m >= 1:
            if recovery:
                self._clear_stall()
                return goal
            self._stall_anchor = origin.copy()
            self._stall_since = now
            self._unstick_goal = None
            return goal

        # Active unstick window: hold clean escape point until moved >= unstick_escape_m or window expires
        if self._unstick_goal is not None:
            if math.dist(origin, self._unstick_goal) < 0.45 or (
                self._stall_anchor is not None and math.dist(origin, self._stall_anchor) >= self.unstick_escape_m
            ):
                self._unstick_goal = None
                self._stall_anchor = origin.copy()
                self._stall_since = now
                self._unstick_attempt = 0
                return goal
            if (now < self._unstick_until and planner.safe.valid(self._unstick_goal)
                    and (self.unstick_valid_fn is None or self.unstick_valid_fn(self._unstick_goal))):
                return self._unstick_goal.copy()
            self._unstick_goal = None

        if self._stall_anchor is None or math.dist(origin, self._stall_anchor) >= self.stall_radius_m:
            self._stall_anchor = origin.copy()
            self._stall_since = now
            self._unstick_attempt = 0
            return goal

        delay = self.recovery_stall_s if recovery else self.stall_delay_s
        if math.dist(origin, goal) <= 1.4 or self._stall_since is None or now - self._stall_since < delay:
            return goal

        # Search for a reachable escape point after the configured stall interval.
        open_hub = np.array([9.6, 10.4] if float(origin[1]) >= 8.2 else [9.4, 4.2], dtype=np.float64)
        best = None
        rot = (self._unstick_attempt % 4) * (math.pi / 4.0)
        radii = (2.4, 3.0, 1.8, 1.2) if self.unstick_escape_m > 1.0 else (1.5, 2.2, 1.0)
        for radius in radii:
            for k in range(16):
                ang = rot + k * (2.0 * math.pi / 16.0)
                cand = np.asarray(origin, dtype=np.float64) + radius * np.array([math.cos(ang), math.sin(ang)])
                if cand[0] < 1.2 or cand[0] > 26.8 or cand[1] < 0.9 or cand[1] > 14.1:
                    continue
                if self.unstick_valid_fn is not None:
                    if not self.unstick_valid_fn(cand):
                        continue
                elif ((cand[0] < 10.8 and cand[1] > 11.1)
                      or (10.6 <= cand[0] <= 17.4 and 4.6 <= cand[1] <= 10.2)):
                    continue
                if not planner.safe.valid(cand) or not planner.segment(origin, cand, True):
                    continue
                dh = abs(planner.guard.height(cand) - planner.guard.height(origin))
                score = math.dist(cand, open_hub) + 6.0 * dh - 0.35 * radius
                if best is None or score < best[0]:
                    best = (score, cand)
            if best is not None:
                break
        if best is not None:
            self._unstick_goal = np.asarray(best[1], dtype=np.float32)
            self._unstick_until = now + self.unstick_hold_s
            self._unstick_attempt += 1
            self.unstick_triggers += 1
            return self._unstick_goal.copy()
        return goal

    def predict(self, env, row, defense_goal=None):
        """Project active goals once. hp_enter_fn(origin, base) overrides entry only."""
        origin = localization(row["obs"][:334])
        if self.hp_enter_fn is None:
            goal = self._dispatch(env, row, defense_goal, origin)
        else:
            # The incumbent updates its demand inside predict. Preserve that timing
            # and its completion pulse while matching the preemption monitor.
            monitors = [self.demand_monitor]
            if isinstance(self.resource, ResourceDemand) and self.resource is not self.demand_monitor:
                monitors.append(self.resource)
            saved = [m.hp_enter for m in monitors]
            try:
                for monitor, base in zip(monitors, saved):
                    threshold = self.hp_enter_fn(origin, base)
                    if not 0 <= threshold <= monitor.hp_leave:
                        raise ValueError("hp_enter must be in [0, hp_leave]")
                    monitor.hp_enter = threshold
                goal = self._dispatch(env, row, defense_goal, origin)
            finally:
                for monitor, base in zip(monitors, saved):
                    monitor.hp_enter = base
        if self.goal_projector is not None and row["decision_active"] and goal is not None:
            goal = self.goal_projector(origin, goal, getattr(env, "planner", None))
        return goal

    def _dispatch(self, env, row, defense_goal, origin):
        obs334 = row["obs"][:334]
        now = float(env.frame["time"])
        if self.last_now is not None and now < self.last_now:
            now = self.last_now
        self.last_now = now

        monitor_enabled = self.unified_guard or self.hp_enter_fn is not None or self.resource is self.demand_monitor
        if monitor_enabled:
            self.demand_monitor.update(obs334, now)

        if not row["decision_active"]:
            self._activate(self.baseline)
            goal = self.baseline.predict(env, row, defense_goal)
            self.mode = getattr(self.baseline, "mode", "inactive")
            self.action_source = "inactive"
            self._stall_anchor = None
            self._stall_since = None
            self._unstick_goal = None
            return goal

        # Update pure-protocol link & enemy-sight trackers (strictly from obs334!)
        tctx = extract_tactical_context(obs334)
        n_close_7m = sum(1 for e in tctx["enemies"] if e[0] <= 7.2)
        self_age_s = float(obs334[3 * FIELD_INDEX["ally.7.x"] + 2]) * 5.0
        enemy_ages = [float(obs334[3 * FIELD_INDEX[f"enemy.{s}.x"] + 2]) * 5.0 for s in (1, 3, 4, 7) if f"enemy.{s}.x" in FIELD_INDEX]
        degraded_now = float(self_age_s > 0.35 or (sum(a > 0.85 for a in enemy_ages) >= 3))
        self.link_degraded_ema = 0.80 * self.link_degraded_ema + 0.20 * degraded_now
        if tctx["enemies"]:
            self.last_enemy_seen_t = now
            self.idle_no_enemy_s = 0.0
        else:
            self.idle_no_enemy_s = max(0.0, now - self.last_enemy_seen_t)

        # Peek resource demand without hijacking execution
        demand_active = bool(self.resource.active or (monitor_enabled and self.demand_monitor.active))
        coord_ctx = extract_coord_context(obs334, tracker=self.coord_tracker, now=now) if self.coord_tracker is not None else None

        _, candidates, events = build_candidates_and_events(
            obs334,
            now,
            origin,
            getattr(env, "planner", None),
            self.memory,
            link_degraded_ema=self.link_degraded_ema,
            idle_no_enemy_s=self.idle_no_enemy_s,
            demand_active=demand_active,
            enable_opponent_memory=self.enable_opponent_memory,
            coord_ctx=coord_ctx,
            strict_rusher_guard=self.strict_rusher_guard,
            unified_guard=self.unified_guard,
            forward_core_mode=self.forward_core_mode,
            include_legacy_mdn=not self.disable_legacy_mdn,
            include_central_lock=not self.disable_central_lock,
            highland_evade_mode=self.highland_evade_mode,
        )
        progress = self._compute_active_progress(obs334, origin, env)
        active_task, record = self.arbitrator.step(now, candidates, events=events, active_progress=progress)

        self.decision_reasons[record.reason] += 1
        if record.reason == "preempt":
            self.preempt_count += 1
        if any("window_expired_after_preempt" in n for n in record.notes):
            self.expired_after_preempt += 1
        if self.last_task_key is not None and record.selected != self.last_task_key:
            self.task_switches += 1
        self.last_task_key = record.selected

        if len(self.recent_records) < 40 or record.reason in ("positive_margin", "preempt", "highest_utility"):
            if len(self.recent_records) < 120:
                self.recent_records.append(
                    {
                        "t": round(now, 1),
                        "selected": record.selected[0],
                        "reason": record.reason,
                        "margin": None if record.margin is None else round(float(record.margin), 2),
                        "state": record.state.value,
                        "notes": list(record.notes),
                    }
                )

        # Dispatch strictly to the executor authorized by TaskArbitrator
        exec_id = active_task.candidate.executor_id
        self.executor_ticks[exec_id] += 1
        planner = getattr(env, "planner", None)

        if self._recovery_guard and exec_id != "recovery_supervisor":
            self._clear_stall()
            self._recovery_guard = False
        if exec_id != "central_lock":
            ctrl = {
                "baseline_8192": self.baseline,
                "recovery_supervisor": self.baseline,
                "idle": self.baseline,
                "mdn_v4_best": self.mdn_best,
                "mdn_v4_final": self.mdn_final,
                "ally_press": self.ally_press,
                "ally_evade": self.ally_evade,
            }[exec_id]
            if ctrl is None:
                raise RuntimeError(f"unavailable executor: {exec_id}")
            self._activate(ctrl)
            goal = ctrl.predict(env, row, defense_goal)
            self.mode = getattr(ctrl, "mode", "chase")
            self.action_source = f"arch_{exec_id}"
            if exec_id == "recovery_supervisor":
                if self.unstick_in_recovery:
                    goal = self._apply_stall_unstick(origin, goal, now, n_close_7m,
                                                     planner, recovery=True)
            elif self.unified_guard and self.mode == "chase" and goal is not None:
                if exec_id in ("mdn_v4_best", "mdn_v4_final") and self.goal_projector is None:
                    goal = project_corridor_safe_goal(origin, goal, planner)
                goal = self._apply_stall_unstick(origin, goal, now, n_close_7m, planner)
            return goal

        # Direct navigation runs no expert. Re-entry needs a fresh temporal state.
        self._activate(None if self._reset_on_handoff else self.baseline)
        target = np.asarray(CANONICAL_OWN_CENTRAL, dtype=np.float32)
        goal = target
        if origin is not None and planner is not None and math.dist(origin, target) > 3.0 and not planner.segment(origin, target):
            safe_dest = target
            if not planner.safe.valid(safe_dest):
                idx = planner.nearest(safe_dest)
                if idx is not None:
                    safe_dest = planner.points[idx]
            wp = planner.waypoint(origin, safe_dest, lookahead=4.2)
            if wp is not None:
                goal = np.asarray(wp, dtype=np.float32)
        self.mode = "chase"
        self.action_source = "arch_central_lock"
        return goal

    def audit(self) -> dict:
        return {
            "group": self.group,
            "executor_ticks": dict(self.executor_ticks),
            "decision_reasons": dict(self.decision_reasons),
            "task_switches": int(self.task_switches),
            "preempt_count": int(self.preempt_count),
            "expired_after_preempt": int(self.expired_after_preempt),
            "unstick_triggers": int(self.unstick_triggers),
            "opponent_summary": self.memory.opponent.summary(),
            "recent_records_count": len(self.recent_records),
        }
