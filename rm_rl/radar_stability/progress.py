"""Bounded intermediate goals for repeated motion orders with no measured progress."""
import math

import numpy as np


class MotionProgress:
    WAIT_S = 6.
    MOVE_M = .30
    ATTEMPT_S = 3.
    MAX_ATTEMPTS = 3

    def __init__(self):
        self.last_stamp = None
        self.anchor = None
        self.anchor_s = None
        self.samples = 0
        self.site = None
        self.visited = []
        self.detour = None
        self.deadline = None
        self.blocked_goal = None
        self.state = 'monitoring'
        self.events = []

    def suspend(self):
        self.anchor = None
        self.samples = 0
        self.detour = None
        self.state = 'monitoring'

    def update(self, origin, stamp, now, previous_goal, desired, planner):
        self.state = 'monitoring'
        if self.site is not None and math.dist(origin, self.site) >= 1.4:
            self.site = None
            self.visited.clear()
            self.blocked_goal = None
        if stamp > (self.last_stamp if self.last_stamp is not None else -math.inf) + 1e-5:
            self.last_stamp = stamp
            if self.anchor is None or math.dist(origin, self.anchor) >= self.MOVE_M:
                self.anchor, self.anchor_s, self.samples = origin.copy(), stamp, 1
            else:
                self.samples += 1

        if self.detour is not None:
            if math.dist(origin, self.detour) < .27:
                self._finish_attempt(now, 'reached')
                return None
            if now < self.deadline and planner.segment(origin, self.detour, True):
                self.state = 'detour'
                return self.detour
            self._finish_attempt(now, 'timeout_or_route_changed')

        if self.blocked_goal is not None:
            if math.dist(desired, self.blocked_goal) <= 1.5:
                self.state = 'hold_after_exhaustion'
                return origin
            self.blocked_goal = None
            self.anchor, self.anchor_s, self.samples = origin.copy(), stamp, 1

        if previous_goal is None or math.dist(origin, previous_goal) <= 1.1:
            self.anchor, self.anchor_s, self.samples = origin.copy(), stamp, 1
            return None
        if self.samples < 5 or self.anchor_s is None or stamp - self.anchor_s + 1e-5 < self.WAIT_S:
            return None

        if self.site is None:
            self.site = origin.copy()
        if len(self.visited) < self.MAX_ATTEMPTS:
            candidate = self._choose(origin, previous_goal, planner)
            if candidate is not None:
                self.visited.append(candidate.copy())
                self.detour, self.deadline = candidate, now + self.ATTEMPT_S
                self.state = 'detour'
                self.events.append(dict(time=now, event='started', origin=origin.tolist(), goal=candidate.tolist()))
                return candidate
        self.blocked_goal = desired.copy()
        self.state = 'hold_after_exhaustion'
        self.events.append(dict(time=now, event='exhausted', origin=origin.tolist()))
        return origin

    def _finish_attempt(self, now, event):
        self.events.append(dict(time=now, event=event, goal=self.detour.tolist()))
        self.detour = None
        self.anchor = None
        self.samples = 0

    def _choose(self, origin, failing_goal, planner):
        ahead = failing_goal - origin
        ahead = ahead / np.linalg.norm(ahead)
        # Favor leaving the failing heading over sending the same obstruction
        # again. Every offered coordinate must have a direct local route.
        choices = []
        for angle in np.linspace(0., 2. * math.pi, 16, endpoint=False):
            unit = np.array([math.cos(angle), math.sin(angle)])
            alignment = float(unit @ ahead)
            if alignment > .35:
                continue
            for radius in (.75, 1.05):
                point = origin + radius * unit
                if any(math.dist(point, visited) < .6 for visited in self.visited):
                    continue
                if not planner.safe.valid(point) or not planner.segment(origin, point, True):
                    continue
                heights = [planner.guard.height(origin + fraction * (point-origin))
                           for fraction in (0., .25, .5, .75, 1.)]
                score = 4. * (max(heights) - min(heights)) + alignment - .12 * radius
                choices.append((score, point))
        return min(choices, key=lambda item: item[0])[1] if choices else None
