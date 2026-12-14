"""Opt-in radar controller for the checked near-station navigation branch."""
from rm_rl.adaptive_cross7.support_v2 import Controller as Base
from rm_rl.goal_contract7.boundary import Boundary

from .boundary import PublishedBoundary
from .selector import RouteAgreementSelector
from .task import RouteProgressTask


_COMMAND_STATE = ('filter', 'raw', 'rejected', 'previous_xy', 'previous_t')


class Controller(Base):
    def __init__(self, config, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        self.route_selector = None
        self.goal_publication = None

    def predict(self, env, row, defense_goal=None):
        raw = super().predict(env, row, defense_goal)
        self.goal_publication = None
        if self.mode != 'recovery' or self.action_source == 'inactive':
            if isinstance(env.command, PublishedBoundary):
                previous = env.command
                env.command = Boundary(self.c, self.task)
                for name in _COMMAND_STATE:
                    setattr(env.command, name, getattr(previous, name))
            self.route_selector = None
            return raw

        if not isinstance(self.task, RouteProgressTask):
            self.task = RouteProgressTask(env.planner, self.task.start, self.demand)
            self.task.update(row['obs'], env.frame['time'])

        if self.route_selector is None or self.route_selector.planner is not env.planner:
            self.route_selector = RouteAgreementSelector(
                env.planner, env.side, passage_limit=1.05, prefer_clearance=True,
                retry_after=3., retry_clearance=.45)
        if not isinstance(env.command, PublishedBoundary):
            previous = env.command
            env.command = PublishedBoundary(self.c, self.task, self.route_selector)
            for name in _COMMAND_STATE:
                setattr(env.command, name, getattr(previous, name))
        else:
            env.command.task = self.task
            env.command.selector = self.route_selector

        decision = self.route_selector.select(self.task, row['obs'], raw)
        self.goal_publication = {
            'raw': raw.tolist(),
            'published': None if decision.xy is None else decision.xy.tolist(),
            'reason': decision.reason,
        }
        if decision.reason != 'raw':
            self.action_source = 'station_' + decision.reason
        return decision.xy
