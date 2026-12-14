"""Endpoint legality and public-map connectivity for continuous goals."""
from copy import copy
from dataclasses import dataclass
import math

import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.specialist7.boundary import repair


@dataclass(frozen=True)
class GoalDecision:
    xy: np.ndarray | None
    reason: str


def route_length(route):
    return sum(math.dist(a, b) for a, b in zip(route, route[1:]))


class GoalSelector:
    def __init__(self, planner, edge_clearance=0.75, repair_limit=0.8):
        self.planner = planner
        self.endpoint_guard = copy(planner.safe)
        self.endpoint_guard.margin = max(edge_clearance, planner.safe.margin)
        self.repair_limit = repair_limit
        self.previous = None

    def route(self, origin, goal):
        goal = np.asarray(goal, dtype=np.float32)
        if goal.shape != (2,) or not np.isfinite(goal).all():
            return None
        if not self.endpoint_guard.valid(goal):
            return None
        return self.planner.route(origin, goal)

    def select(self, obs, proposed, fallback=None):
        origin = localization(obs)
        if origin is None or not np.isfinite(origin).all():
            return GoalDecision(None, 'missing_localization')
        raw = np.asarray(proposed, dtype=np.float32)
        if raw.shape == (2,) and np.isfinite(raw).all():
            if self.route(origin, raw) is not None:
                return self._publish(raw, 'raw')
            candidate = repair(raw, origin, self.endpoint_guard, self.repair_limit)
            if candidate is not None and self.route(origin, candidate) is not None:
                return self._publish(candidate, 'local_repair')
            # The nearest obstacle-safe point can belong to an inaccessible
            # component. Probe nearby points, checking both contracts together.
            candidate = self._nearby(origin, raw)
            if candidate is not None:
                return self._publish(candidate, 'reachable_repair')
        if self.previous is not None and self.route(origin, self.previous) is not None:
            return self._publish(self.previous, 'previous_reachable')
        if fallback is not None and self.route(origin, fallback) is not None:
            return self._publish(fallback, 'task_fallback')
        return GoalDecision(None, 'no_reachable_target')

    def _nearby(self, origin, raw):
        if np.linalg.norm(np.clip(raw, [0., 0.], [28., 15.]) - raw) > self.repair_limit:
            return None
        # Use sampling only to repair rejected coordinates. Admissible proposals
        # and the continuous projection above are never quantized.
        for radius in np.linspace(self.repair_limit / 4., self.repair_limit, 4):
            candidates = []
            for theta in np.linspace(0., 2. * math.pi, 16, endpoint=False):
                p = np.asarray(raw + radius * np.array([math.cos(theta), math.sin(theta)]), np.float32)
                if math.dist(p, raw) <= self.repair_limit + 1e-6 and self.endpoint_guard.valid(p):
                    candidates.append(p)
            for p in sorted(candidates, key=lambda p: math.dist(p, origin)):
                if self.route(origin, p) is not None:
                    return p
        return None

    def _publish(self, xy, reason):
        self.previous = np.asarray(xy, dtype=np.float32).copy()
        return GoalDecision(self.previous.copy(), reason)
