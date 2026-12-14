"""Keep one continuous service target while the published map requires a detour."""
import math

import numpy as np

from rm_rl.adaptive_cross7.support_v2 import Controller as BaseController
from rm_rl.continuous_scratch.boundary import localization


class StationCommitment:
    def __init__(self, wait_seconds=0.):
        self.wait_seconds = wait_seconds
        self.task = None
        self.checked = False
        self.goal = None
        self.entry = None

    def select(self, task, obs, proposed):
        """Return the published coordinate and whether this guard selected it."""
        if task is not self.task:
            self.task = task
            self.checked = False
            self.goal = None
            self.entry = None
        origin = localization(obs)
        if origin is None or task.phase in ('failed', 'complete') or task.goal is None:
            return proposed, False
        if self.goal is not None:
            return self.goal.copy(), True
        if self.checked or task.phase != 'transit':
            return proposed, False
        if task.now - task.start + 1e-7 < self.wait_seconds:
            return proposed, False

        self.checked = True
        direct = math.dist(origin, task.goal)
        route = task.planner.route(origin, task.goal)
        if route is None:
            return proposed, False
        remaining = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
        if remaining >= 2. * direct and remaining - direct >= 3.:
            self.goal = np.asarray(task.goal, np.float32).copy()
            self.entry = dict(direct_m=direct, planned_m=remaining,
                              origin=origin.tolist(), goal=self.goal.tolist())
            return self.goal.copy(), True
        return proposed, False


class Controller(BaseController):
    """Apply the radar-side selection to the existing recovery branch."""

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.station_commitment = StationCommitment(config.get('station_commit_wait_s', 0.))

    def predict(self, env, row, defense_goal=None):
        proposed = super().predict(env, row, defense_goal)
        if self.action_source == 'recovery_network':
            published, committed = self.station_commitment.select(self.task, row['obs'], proposed)
            if committed:
                self.action_source = 'station_detour_commitment'
            return published
        return proposed
