"""Check that temporary service targets make progress along a feasible detour."""
import math

import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from .selector import GoalSelector, route_length


class ServiceGoalSelector(GoalSelector):
    def __init__(self, planner, **kwargs):
        super().__init__(planner, **kwargs)
        self.task = None
        self.detour = False

    def select_service(self, task, obs, proposed):
        if task is not self.task:
            self.task = task
            self.detour = False
            self.previous = None

        origin = localization(obs)
        if (origin is None or not np.isfinite(origin).all()
                or task.phase != 'transit' or task.goal is None):
            return self.select(obs, proposed, task.goal)

        route = self.route(origin, task.goal)
        if route is None:
            return self.select(obs, proposed)
        remaining = route_length(route)
        straight = math.dist(origin, task.goal)
        self.detour |= remaining >= 2. * straight and remaining - straight >= 3.
        if not self.detour or straight <= .55:
            return self.select(obs, proposed, task.goal)

        raw = np.asarray(proposed, np.float32)
        to_proposal = self.route(origin, raw)
        onward = self.route(raw, task.goal) if to_proposal is not None else None
        if onward is not None:
            remaining_at_proposal = route_length(onward)
            follows_route = route_length(to_proposal) + remaining_at_proposal <= remaining + .85
            if follows_route and remaining_at_proposal <= remaining - .35:
                return self._publish(raw, 'raw')

        # Let the existing executor plan to the verified station endpoint.
        return self._publish(task.goal, 'detour_goal')
