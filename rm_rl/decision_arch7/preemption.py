"""One bounded takeover at a time. Event intervals are [issued_at, expires_at)."""
from dataclasses import dataclass
from .lifecycle import MissionTask
from .types import Candidate


@dataclass(frozen=True)
class PausedTaskSlot:
    task: MissionTask
    paused_at: float


class PreemptionManager:
    def __init__(self):
        self.slot = None
        self.event = None
        self._seen = {}

    def begin(self, now, events, current, available, notes):
        """Resolve payload['candidate'] or payload['kind'] against valid choices."""
        self._seen = {k: end for k, end in self._seen.items() if now < end}
        for event in sorted(events, key=lambda e: e.severity, reverse=True):
            key = (event.kind, event.issued_at)
            if key in self._seen or not event.issued_at <= now < event.expires_at:
                notes.append(f"{event.kind}:duplicate_or_inactive")
                continue
            target = event.payload.get("candidate")
            if isinstance(target, Candidate):
                choice = available.get(target.key)
            else:
                kind = event.payload.get("kind", event.kind)
                choice = next((c for c in available.values() if c.kind == kind), None)
            if choice is None or current and current.candidate.key == choice.key:
                notes.append(f"{event.kind}:no_takeover")
                continue
            if current:
                current.pause(now)
                self.slot = PausedTaskSlot(current, now)
            self._seen[key] = event.expires_at
            self.event = event
            return choice
        return None

    def finish(self, now, available, recheck, notes):
        """Return a paused contender, never automatically install it."""
        slot, self.slot, self.event = self.slot, None, None
        if slot is None:
            return None
        task = slot.task
        fresh = available.get(task.candidate.key)
        deadline = task.abs_deadline_s
        if fresh is not None and fresh.abs_deadline_s is not None:
            deadline = fresh.abs_deadline_s if deadline is None else min(deadline, fresh.abs_deadline_s)
        task.abs_deadline_s = deadline
        if fresh is None:
            task.cancel("invalid_after_preempt")
        elif recheck and deadline is not None and now + fresh.eta_s > deadline:
            task.cancel("window_expired_after_preempt")
        else:
            task.candidate = fresh
            return task
        notes.append(task.reason)
        return None
