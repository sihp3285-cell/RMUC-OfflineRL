"""Measure recovery progress along the route instead of the straight-line shortcut."""
import math

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.radar_goal_contract.selector import route_length
from rm_rl.recovery_supervisor7.tasks import SupplyTask


class RouteProgressTask(SupplyTask):
    def __init__(self, planner, now, demand):
        super().__init__(planner, now, demand)
        self.route_best = math.inf
        self.route_progress_at = now

    def update(self, obs, now):
        if self.last_update == now:
            return
        # The base still owns resource state, arrival, and the overall deadline.
        # Its straight-line no-progress check is superseded for this task.
        self.last_progress = now
        super().update(obs, now)
        origin = localization(obs)
        route = None if origin is None or self.goal is None else self.planner.route(origin,self.goal)
        if route is not None:
            remaining = route_length(route)
            if remaining <= self.route_best - .25:
                self.route_best, self.route_progress_at = remaining, now
        self.last_progress = self.route_progress_at
        if self.phase != 'failed' and not self.inside and now - self.last_progress >= 24.:
            self.phase, self.failure = 'failed', 'no_route_progress'
