"""Wire checked service coordinates to the radar controller's output."""
from rm_rl.adaptive_cross7.support_v2 import Controller as BaseController

from .station import ServiceGoalSelector


class Controller(BaseController):
    """Return None to withdraw the navigation target when none is admissible."""

    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.goal_selector = None
        self.goal_publication = None

    def predict(self, env, row, defense_goal=None):
        raw = super().predict(env, row, defense_goal)
        if self.mode != 'recovery' or self.action_source == 'inactive':
            self.goal_selector = None
            self.goal_publication = None
            return raw

        if self.goal_selector is None or self.goal_selector.planner is not env.planner:
            self.goal_selector = ServiceGoalSelector(env.planner)
        decision = self.goal_selector.select_service(self.task, row['obs'], raw)
        self.goal_publication = {
            'raw': raw.tolist(),
            'published': None if decision.xy is None else decision.xy.tolist(),
            'reason': decision.reason,
        }
        if decision.reason != 'raw':
            self.action_source = 'station_' + decision.reason
        return decision.xy
