"""Expected utility and strict switching threshold."""
from dataclasses import dataclass, field
from math import inf, isfinite
from .types import Assessment


@dataclass
class UtilityConfig:
    time_weight: float = 1.
    base_tol: float = 0.
    switch_costs: dict = field(default_factory=dict)
    engage_interrupt_cost: float = 0.
    ping_pong_cost: float = 1.
    failure_weight: float = .5
    decay_s: float = 25.
    no_progress_s: float = 15.

    @classmethod
    def from_dict(cls, values):
        return cls(**values)


def assess(cand, memory, now, cfg):
    cost = cfg.time_weight * cand.time_cost
    p = cand.p_succ
    rejection = None
    if not cand.valid:
        rejection = "invalid"
    elif not all(map(isfinite, (p, cand.r_succ, cost, cand.extra_loss, cand.eta_s))) or not (
            0 <= p <= 1 and cand.eta_s >= 0):
        rejection = "invalid_inputs"
    elif cand.abs_deadline_s is not None and now > cand.abs_deadline_s:
        rejection = "window_expired"
    elif memory is not None:
        evidence = max((memory.task.penalty(key, now, cfg.decay_s)
                        for key in memory.task.failures if key[:3] == cand.scope), default=0.)
        p *= max(0., 1 - cfg.failure_weight * evidence)
    reward = p * cand.r_succ
    score = None if rejection else reward - cost - cand.extra_loss
    return Assessment(cand, p, reward, cost, cand.extra_loss, score, rejection)


def score_candidate(cand, memory, now, cfg):
    score = assess(cand, memory, now, cfg).score
    return -inf if score is None else score


def should_switch(cur_task, cur_score, best_cand, best_score, switch_cost, tol):
    margin = best_score - cur_score - switch_cost - tol
    if not best_cand.valid or not isfinite(best_score):
        return False, margin
    forced = cur_task is None or cur_task.terminal or not cur_task.candidate.valid
    return forced or margin > 0, margin
