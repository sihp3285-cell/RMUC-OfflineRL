"""Fail-stop ownership at the boundary between a recovery task and movement."""

import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.waypoint.protocol27 import value
from rm_rl.waypoint.radar import canonical_xy


class RecoveryMotion:
    """Use an existing goal boundary and drive factory with explicit stop/reset."""

    def __init__(self, boundary, guard, side, new_drive):
        self.boundary = boundary
        self.guard = guard
        self.side = side
        self.new_drive = new_drive
        self.drive = new_drive()
        self.memory = {}
        self.goal = None
        self.stop_reason = None
        self.stop_sent_tick = None
        self.stop_ack_tick = None
        self.events = []

    def _clear_target(self):
        self.goal = None
        target_filter = self.boundary.filter
        target_filter.current = target_filter.pending = None
        target_filter.since = target_filter.pending_since = 0.
        self.boundary.raw = np.zeros(2, dtype=np.float32)
        self.boundary.rejected = False
        self.boundary.reject_since = None
        self.memory.clear()

    def prepare(self, features, proposed, now):
        task = self.boundary.task
        if self.stop_reason is None:
            if task.phase == "failed":
                self.stop_reason = task.failure or "task_failed"
            elif value(features, "ally.7.alive") == 0:
                self.stop_reason = "inactive"
            elif localization(features) is None:
                self.stop_reason = "missing_localization"
            if self.stop_reason is not None:
                self._clear_target()
                self.events.append(dict(event="stop_requested", time=now, reason=self.stop_reason))
        if self.stop_reason is not None:
            self.boundary.last = dict(active=False, reason=self.stop_reason, stop_requested=True)
            return None
        self.goal = self.boundary.apply(features, proposed, now, self.guard)
        return self.goal

    def command(self, robot, observation):
        if self.stop_reason is not None:
            if self.stop_sent_tick is None:
                self.stop_sent_tick = observation["tick"]
            return {"move": (0., 0.)}
        goal = None if self.goal is None else canonical_xy(*map(float, self.goal), self.side)
        return self.drive(robot, goal, observation, self.memory, .08)

    def acknowledge_step(self, frame):
        """Call after successful application of the command to the backend."""
        if self.stop_sent_tick is None or self.stop_ack_tick is not None:
            return
        if frame["tick"] > self.stop_sent_tick:
            self.stop_ack_tick = frame["tick"]
            self.events.append(dict(event="stop_acknowledged", tick=frame["tick"], time=frame["time"]))

    def rearm(self, task, features, now):
        """Only an explicit, fresh task can resume after a confirmed stop."""
        if self.stop_ack_tick is None:
            raise RuntimeError("Stop has not been acknowledged")
        if task is self.boundary.task or task.phase != "acquire":
            raise ValueError("Rearm requires a fresh task")
        if localization(features) is None or value(features, "ally.7.alive") != 1:
            raise ValueError("Rearm requires live, valid localization")
        self.drive = self.new_drive()
        self._clear_target()
        self.boundary.task = task
        self.stop_reason = self.stop_sent_tick = self.stop_ack_tick = None
        self.events.append(dict(event="rearmed", time=now))
