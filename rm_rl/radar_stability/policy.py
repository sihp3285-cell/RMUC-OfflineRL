"""Use actual received localization to supervise the frozen coordinate policy."""
import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.radar_resilience.policy import GuardedController
from rm_rl.waypoint.protocol27 import FIELD_INDEX

from .progress import MotionProgress


class StableController(GuardedController):
    def __init__(self, config, return_enabled=True, route_enabled=False):
        super().__init__(config, return_enabled, route_enabled)
        self.progress = MotionProgress()

    def predict(self, env, row, defense_goal=None):
        command = env.command
        previous = command.filter.current
        if any(command.last.get(k) for k in ('route_unavailable', 'unresolved', 'task_failed')):
            previous = None
        goal = super().predict(env, row, defense_goal)
        if (goal is None or self.link_mode != 'normal' or self.action_source != 'chase_network'):
            self.progress.suspend()
            return goal

        age = float(row['obs'][3 * FIELD_INDEX['ally.7.x'] + 2]) * 5.
        if age > 1.25:
            self.progress.suspend()
            return goal
        now = float(env.frame['time'])
        origin = localization(row['obs'])
        replacement = self.progress.update(origin, now - age, now, previous, goal, env.planner)
        if replacement is None:
            return goal
        self.last_trusted_chase_s = None
        self.previous_driver = None
        if self.progress.state == 'hold_after_exhaustion':
            # Let the receiving lease expire so its own navigator can take
            # over. Repeated hold coordinates would keep that lease alive.
            self.output_mode = 'released_after_exhaustion'
            return None
        self.output_mode = self.progress.state
        if not env.planner.safe.valid(replacement) or not env.planner.segment(origin, replacement, True):
            return None
        return self._replace_goal(env, np.asarray(replacement, np.float32))

    def audit(self):
        return dict(**super().audit(), motion_progress=self.progress.state,
                    progress_events=len(self.progress.events))
