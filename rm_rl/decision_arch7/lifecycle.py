"""Task timing uses monotonic seconds. Observations describe the current instant."""
from math import inf
from .types import Candidate, TaskState as S


class MissionTask:
    def __init__(self, candidate: Candidate, now=0., *, required_hold_s=inf,
                 no_progress_s=15.):
        self.candidate = candidate
        self.abs_deadline_s = candidate.abs_deadline_s
        self.required_hold_s = candidate.meta.get("required_hold_s", required_hold_s)
        self.no_progress_s = candidate.meta.get("no_progress_s", no_progress_s)
        self.state = S.PENDING
        self.reason = None
        self.exec_elapsed_s = self.hold_elapsed = 0.
        self.made_progress = False
        self._last = now
        self._distance = None
        self._progress_at = 0.

    @property
    def terminal(self):
        return self.state in (S.COMPLETE, S.FAILED, S.CANCELLED)

    def _tick(self, now):
        dt = now - self._last
        if dt < 0:
            raise ValueError("time moved backwards")
        if self.state in (S.TRANSIT, S.HOLD_ENGAGE):
            self.exec_elapsed_s += dt
            if self.state == S.HOLD_ENGAGE:
                self.hold_elapsed += dt
        self._last = now

    def start(self, now):
        if self.state != S.PENDING:
            raise ValueError("only pending tasks can start")
        self._tick(now)
        self.state = S.TRANSIT
        return self

    def pause(self, now):
        if self.state not in (S.TRANSIT, S.HOLD_ENGAGE):
            raise ValueError("not running")
        self._tick(now)
        self._prior = self.state
        self.state = S.PAUSED

    def resume(self, now):
        if self.state != S.PAUSED:
            raise ValueError("not paused")
        self._tick(now)
        self.state = self._prior

    def cancel(self, reason):
        if not self.terminal:
            self.state, self.reason = S.CANCELLED, reason

    def update_progress(self, now, remaining_dist=None, engaged_or_holding=False,
                        goal_confirmed=False, route_ok=True):
        self._tick(now)
        if self.terminal or self.state == S.PAUSED:
            return self.state
        if self.state == S.PENDING:
            self.start(now)
        if self.abs_deadline_s is not None and now > self.abs_deadline_s:
            self.cancel("window_expired")
        elif goal_confirmed or (self.state == S.HOLD_ENGAGE and
                                self.hold_elapsed >= self.required_hold_s):
            self.state, self.reason = S.COMPLETE, "goal_confirmed" if goal_confirmed else "held"
        elif not route_ok:
            self.state, self.reason = S.FAILED, "route_invalid"
        elif engaged_or_holding:
            self.state = S.HOLD_ENGAGE
            self.made_progress = True
            if self.required_hold_s <= 0:
                self.state, self.reason = S.COMPLETE, "held"
        else:
            if self.state == S.HOLD_ENGAGE:
                self._distance = None
                self.hold_elapsed = 0.
            self.state = S.TRANSIT
            if remaining_dist is not None:
                if self._distance is None or self._distance - remaining_dist >= .5:
                    self.made_progress |= self._distance is not None
                    self._distance = remaining_dist
                    self._progress_at = self.exec_elapsed_s
                elif self.exec_elapsed_s - self._progress_at >= self.no_progress_s:
                    self.state, self.reason = S.FAILED, "transit_no_progress"
        return self.state
