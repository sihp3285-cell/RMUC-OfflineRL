"""Two-controller adapter. The primary owns episode supervision and resource state."""
from collections import Counter
from copy import copy
import math

from rm_rl.ally_coord7.features import SpatialTelemetryTracker
from rm_rl.tactical_diversity7.features import extract_tactical_context


class NativeDualRouter:
    """One instance per match. reset() clears routing and recurrent state only.

    Predict primary once each frame, including while lending control. This keeps
    recovery and link checks current. Only a usable fallback coordinate may
    replace a normal primary chase output. Shadow mode never calls fallback.
    """
    def __init__(self, primary_ctrl, fallback_ctrl, *, opening_guard_s=25.,
                 fallback_hold_s=12., cooldown_s=18., stall_radius_m=.75,
                 stall_delay_s=10., min_goal_distance_m=1.6, shadow=False):
        if primary_ctrl is fallback_ctrl or primary_ctrl is None or fallback_ctrl is None:
            raise ValueError("two distinct controllers required")
        for x in (opening_guard_s, fallback_hold_s, cooldown_s, stall_radius_m,
                  stall_delay_s, min_goal_distance_m):
            if not math.isfinite(x) or x < 0:
                raise ValueError("expected finite nonnegative thresholds")
        if not fallback_hold_s:
            raise ValueError("fallback_hold_s must be positive")
        self.primary_ctrl = primary_ctrl
        self.fallback_ctrl = fallback_ctrl
        self.opening_guard_s = opening_guard_s
        self.fallback_hold_s = fallback_hold_s
        self.cooldown_s = cooldown_s
        self.stall_radius_m = stall_radius_m
        self.stall_delay_s = stall_delay_s
        self.min_goal_distance_m = min_goal_distance_m
        self.shadow = shadow
        self._initialize()

    def _initialize(self):
        self._tracker = SpatialTelemetryTracker()
        self._anchor = self._since = self._last = None
        self._until = None
        self._next = 0.
        self._counts = Counter()
        self._reason = "primary"
        self._fallback_frames = 0

    @staticmethod
    def _clear_memory(ctrl):
        reset = getattr(ctrl, "reset_temporal_state", None)
        if callable(reset):
            reset()

    def reset(self):
        self._initialize()
        for ctrl in (self.primary_ctrl, self.fallback_ctrl):
            self._clear_memory(ctrl)

    @property
    def mode(self):
        return self.primary_ctrl.mode

    @property
    def task(self):
        return getattr(self.primary_ctrl, "task", None)

    @property
    def events(self):
        return getattr(self.primary_ctrl, "events", [])

    @property
    def switches(self):
        return getattr(self.primary_ctrl, "switches", 0)

    @property
    def action_source(self):
        ctrl = self.fallback_ctrl if self._until is not None and not self.shadow else self.primary_ctrl
        return getattr(ctrl, "action_source", None)

    def _release(self, now, reason):
        self._anchor = self._since = None
        if self._until is not None:
            if not self.shadow:
                self._clear_memory(self.primary_ctrl)
            self._until = None
            self._next = now + self.cooldown_s
            self._reason = reason

    def _trigger(self, now, ctx, goal, rate):
        if any(e[0] <= 7. for e in ctx["enemies"]):
            self._anchor = None
            return None
        if .42 <= ctx["hp_frac"] <= .78 and rate >= .22:
            return "hp_drop"
        pos = ctx["pos"]
        if math.dist(pos, goal) <= self.min_goal_distance_m:
            self._anchor = None
        elif self._anchor is None or math.dist(pos, self._anchor) > self.stall_radius_m:
            self._anchor, self._since = tuple(pos), now
        elif now - self._since >= self.stall_delay_s:
            return "stall"
        return None

    def predict(self, env, row, defense_goal=None):
        now = float(env.frame["time"])
        if not math.isfinite(now) or (self._last is not None and now < self._last):
            raise ValueError("expected monotonic match time; reset between matches")
        self._last = now
        active = row.get("decision_active", True)
        if not active or row.get("rnn_reset"):
            self._release(now, "inactive")
            self._tracker.reset()
        elif self._until is not None and now >= self._until:
            self._release(now, "expired")

        primary = self.primary_ctrl
        goal = primary.predict(env, row, defense_goal)
        if (not active or goal is None or primary.mode != "chase"
                or getattr(primary, "link_mode", "normal") != "normal"
                or row.get("rnn_reset") or row.get("obs") is None):
            self._release(now, "protected")
            self._tracker.reset()
            return goal

        obs = row["obs"][:334]
        rate, _ = self._tracker.update(obs, now)
        if now < self.opening_guard_s or now < self._next:
            return goal
        if self._until is None:
            ctx = extract_tactical_context(obs)
            if not ctx["pos_valid"]:
                self._anchor = None
                return goal
            reason = self._trigger(now, ctx, goal, rate)
            if reason is None:
                return goal
            self._reason = reason
            self._counts[reason] += 1
            self._until = now + self.fallback_hold_s
            if not self.shadow:
                self._clear_memory(self.fallback_ctrl)
        if self.shadow:
            return goal

        # The native adapter assigns command.task. Keep primary's binding intact.
        view = copy(env)
        if hasattr(env, "command"):
            view.command = copy(env.command)
            if hasattr(env.command, "filter"):
                view.command.filter = copy(env.command.filter)
        fallback = self.fallback_ctrl
        alternate = fallback.predict(view, row, defense_goal)
        if (alternate is None or fallback.mode != "chase"
                or getattr(fallback, "link_mode", "normal") != "normal"):
            self._release(now, "fallback_unavailable")
            return goal
        self._fallback_frames += 1
        return alternate

    def audit(self):
        audit = getattr(self.primary_ctrl, "audit", None)
        return {**(audit() if callable(audit) else {}), "native_router": {
            "shadow": self.shadow, "reason": self._reason,
            "active": "fallback" if self._until is not None and not self.shadow else "primary",
            "hold_until": self._until, "cooldown_until": self._next,
            "triggers": dict(self._counts), "fallback_frames": self._fallback_frames}}
