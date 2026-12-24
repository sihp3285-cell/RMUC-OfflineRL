"""Data exchanged between candidate providers and the decision engine."""
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping


@dataclass(frozen=True)
class StrategicWeights:
    w_firepower: float = 1.
    w_outpost: float = 1.
    w_survival: float = 1.
    w_break_stalemate: float = 1.


@dataclass(frozen=True)
class Candidate:
    kind: str
    executor_id: str
    target_zone: str
    route_bucket: str
    eta_s: float
    valid: bool
    p_succ: float
    r_succ: float
    time_cost: float
    extra_loss: float
    abs_deadline_s: float | None = None
    fallback_kind: str | None = None
    meta: Mapping = field(default_factory=dict)

    @property
    def key(self):
        return self.kind, self.executor_id, self.target_zone, self.route_bucket

    @property
    def scope(self):
        return self.kind, self.target_zone, self.route_bucket


@dataclass(frozen=True)
class PreemptEvent:
    kind: str
    severity: float
    issued_at: float
    expires_at: float
    payload: Mapping = field(default_factory=dict)


class TaskState(str, Enum):
    PENDING = "pending"
    TRANSIT = "transit"
    HOLD_ENGAGE = "hold_engage"
    PAUSED = "paused"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Assessment:
    candidate: Candidate
    adjusted_p: float
    expected_reward: float
    time_cost: float
    extra_loss: float
    score: float | None
    rejection: str | None = None


@dataclass(frozen=True)
class DecisionRecord:
    now: float
    previous: tuple | None
    selected: tuple
    reason: str
    assessments: tuple[Assessment, ...]
    margin: float | None
    switch_cost: float
    tolerance: float
    notes: tuple[str, ...]
    state: TaskState
