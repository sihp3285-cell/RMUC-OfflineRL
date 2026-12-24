"""Bounded histories and time-decayed evidence."""
from collections import deque
from dataclasses import dataclass, field
from math import exp


@dataclass(frozen=True)
class Observation:
    xy: tuple
    last_seen_t: float

    def confidence(self, now, half_life_s=3.5):
        if half_life_s <= 0:
            raise ValueError("positive half-life required")
        return 2 ** (-max(0., now - self.last_seen_t) / half_life_s)


class EnvMemory:
    def __init__(self):
        self.targets = {}

    def observe(self, target_id, xy, now):
        old = self.targets.get(target_id)
        if old is None or now >= old.last_seen_t:
            self.targets[target_id] = Observation(tuple(xy), now)

    def confidence(self, now, half_life_s=3.5):
        return {k: obs.confidence(now, half_life_s) for k, obs in self.targets.items()}


class TaskMemory:
    def __init__(self):
        self.failures = {}

    def record_failure(self, key, now):
        """Keep the most recent actual failure per (kind, zone, route, reason)."""
        if len(key) != 4:
            raise ValueError("expected a scope and reason")
        if not key[-1].startswith("preempt"):
            self.failures[key] = now

    def penalty(self, key, now, decay_s=25.):
        if decay_s <= 0:
            raise ValueError("positive decay time required")
        if key not in self.failures:
            return 0.
        return exp(-max(0., now - self.failures[key]) / decay_s)

    def clear_evidence(self, task_kind, target_zone, route_bucket):
        for key in tuple(self.failures):
            if key[:3] == (task_kind, target_zone, route_bucket):
                del self.failures[key]


class SwitchMemory:
    def __init__(self):
        self.history = deque(maxlen=6)

    def record(self, from_kind, to_kind, t, made_progress=False):
        self.history.append((from_kind, to_kind, t, made_progress))

    def ping_pong_penalty(self, from_kind, to_kind, now, window_s=15.):
        if not self.history or from_kind == to_kind:
            return 0.
        src, dst, t, progressed = self.history[-1]
        return float((src, dst) == (to_kind, from_kind)
                     and not progressed and 0 <= now - t <= window_s)


class OpponentMemory:
    def __init__(self, window=60):
        self.samples = deque(maxlen=window)

    def observe(self, corridor_feed, deep_turtle, close_pack):
        self.samples.append(tuple(map(bool, (corridor_feed, deep_turtle, close_pack))))

    def summary(self):
        names = ("corridor_feed_rate", "deep_turtle_rate", "close_pack_rate")
        return {name: sum(row[i] for row in self.samples) / max(1, len(self.samples))
                for i, name in enumerate(names)}


@dataclass
class DecisionMemory:
    env: EnvMemory = field(default_factory=EnvMemory)
    task: TaskMemory = field(default_factory=TaskMemory)
    switch: SwitchMemory = field(default_factory=SwitchMemory)
    opponent: OpponentMemory = field(default_factory=OpponentMemory)
