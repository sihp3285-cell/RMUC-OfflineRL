"""Check that radar and the existing drive agree on the initial service route."""
import math

import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.radar_goal_contract.selector import GoalDecision
from rm_rl.radar_goal_contract.station import ServiceGoalSelector
from rm_rl.waypoint.radar import canonical_xy


class NativeRoutePreview:
    """Preview the nominal SDK waypoint with received coordinates and a public map."""

    def __init__(self, arena, side):
        from sdk import _prepare_chapter4, _route

        self.graph = _prepare_chapter4(arena, side, False)
        self.path = _route
        self.side = side

    def first(self, origin, target):
        nodes, _, clear, inside = self.graph
        start = canonical_xy(*origin, self.side)
        goal = canonical_xy(*target, self.side)
        near_goal = inside(goal)
        guarded = inside(start, True)
        for strict in (True, False):
            start_options = (guarded, set(guarded)) if guarded else (guarded,)
            for near_start in start_options:
                ignore = ({**near_start, **dict.fromkeys(near_goal)}
                          if isinstance(near_start, dict) else near_start | near_goal)
                if clear(start, goal, ignore, strict):
                    return np.asarray(target, dtype=np.float32)
                step = self.path(self.graph, start, goal, near_start, near_goal, strict, .3)
                if step is not None:
                    return np.asarray(canonical_xy(*nodes[step], self.side), dtype=np.float32)
        return None


class RouteAgreementSelector:
    def __init__(self, planner, side, passage_limit=3.6, prefer_clearance=False, retry_after=None,
                 retry_clearance=None, adaptive=False, early_model=False):
        self.selector = ServiceGoalSelector(planner)
        self.preview = NativeRoutePreview(planner.guard.arena, side)
        self.planner = planner
        self.passage_limit = passage_limit
        self.prefer_clearance = prefer_clearance
        self.retry_after = retry_after
        self.retry_clearance = retry_clearance
        self.adaptive = adaptive
        self.early_model = early_model
        self.passage = None
        self.passage_best = math.inf
        self.passage_progress_at = None
        self.passage_started = None
        self.stalled_targets = []
        self.task = None

    def agrees(self, origin, target):
        if self.selector.route(origin, target) is None:
            return False
        first = self.preview.first(origin, target)
        if first is None:
            return False
        return self.planner.segment(origin, first, True)

    def select(self, task, obs, raw):
        if self.task is not task:
            self.task = task
            self.passage = None
            self.stalled_targets.clear()
        decision = self.selector.select_service(task, obs, raw)
        origin = localization(obs)
        if origin is None or not np.isfinite(origin).all():
            return GoalDecision(None, 'missing_localization')
        limit = self.passage_limit
        if self.adaptive and self.planner.guard.height(origin) < .12 and self._obstacle_gap(origin) > .20:
            limit = 3.6
        if self.early_model and task.now - task.start < 3.:
            tentative = self.selector.select(obs, raw)
            if tentative.xy is not None and self.agrees(origin, tentative.xy):
                return tentative
        if self.passage is not None:
            arrival_margin = min(.60, limit * .45)
            remaining = math.dist(origin, self.passage)
            if remaining >= arrival_margin and self.agrees(origin, self.passage):
                if remaining <= self.passage_best - .18:
                    self.passage_best, self.passage_progress_at = remaining, task.now
                enough_space = (self.retry_clearance is None
                                or (task.now - self.passage_started >= 5.
                                    and self._obstacle_gap(origin) >= self.retry_clearance))
                if (self.retry_after is None or task.now - self.passage_progress_at < self.retry_after
                        or not enough_space):
                    return self.selector._publish(self.passage, 'agreed_passage')
                self.stalled_targets.append((origin.copy(), self.passage))
                self.stalled_targets = self.stalled_targets[-4:]
            self.passage = None

        if (decision.xy is not None
                and (limit >= 3.6 or not self.selector.detour or math.dist(origin, decision.xy) <= limit)
                and self._try_target(origin, decision.xy)):
            return decision

        route = None if task.goal is None else self.selector.route(origin, task.goal)
        if route is not None:
            cumulative = 0.
            candidates = []
            for a, b in zip(route, route[1:]):
                segment = math.dist(a, b)
                if cumulative + segment > limit:
                    point = a + (b-a)*((limit-cumulative)/segment)
                    if limit < 3.6 and self.selector.endpoint_guard.valid(point):
                        candidates.append(point)
                    break
                cumulative += segment
                if cumulative >= .22 and self.selector.endpoint_guard.valid(b):
                    candidates.append(b)
            if self.prefer_clearance and candidates:
                candidates = candidates + self._clearer_candidates(origin, candidates[-1])
            for point in reversed(candidates):
                if self._try_target(origin, point):
                    self.passage = np.asarray(point,np.float32).copy()
                    self.passage_best = math.dist(origin, self.passage)
                    self.passage_progress_at = self.passage_started = task.now
                    return self.selector._publish(self.passage, 'agreed_passage')
        return GoalDecision(None, 'no_agreed_route')

    def _try_target(self, origin, target):
        for stalled_position, stalled_target in self.stalled_targets:
            if math.dist(origin, stalled_position) < 1.2 and math.dist(target, stalled_target) < .40:
                return False
        return self.agrees(origin, target)

    def _clearer_candidates(self, origin, nominal):
        delta = nominal - origin
        length = math.hypot(*delta)
        if length < .4:
            return []
        normal = np.asarray([-delta[1], delta[0]]) / length
        options = [np.asarray(nominal + amount * normal, np.float32)
                   for amount in (-.65, -.45, -.25, 0., .25, .45, .65)]
        options = [p for p in options if self.selector.endpoint_guard.valid(p)]
        return sorted(options, key=lambda p: self._separation(origin, p))

    def _obstacle_gap(self, point):
        x, y = point
        gap = math.inf
        for cx, cy, hw, hh, co, si in self.planner.safe.boxes:
            dx, dy = x-cx, y-cy
            gap = min(gap, max(abs(co*dx+si*dy)-hw, abs(-si*dx+co*dy)-hh))
        return gap

    def _separation(self, origin, point):
        def clearance(p):
            x, y = p
            gap = min(x, 28.-x, y, 15.-y) - self.planner.safe.margin
            return min(gap, self._obstacle_gap(p))
        return sum(clearance(origin+(point-origin)*a) for a in (.25,.5,.75,1.))
