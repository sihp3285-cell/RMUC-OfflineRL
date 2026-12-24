"""One decision per monotonic timestamp, using a complete candidate snapshot."""
from dataclasses import replace

from .lifecycle import MissionTask
from .preemption import PreemptionManager
from .types import Candidate, DecisionRecord, TaskState as S
from .utility import UtilityConfig, assess, should_switch

IDLE = Candidate("idle", "idle", "", "", 0., True, 1., 0., 0., 0.)


class TaskArbitrator:
    def __init__(self, cfg, memory, *, enable_hysteresis=True, enable_memory=True,
                 enable_preempt_recheck=True):
        self.cfg = UtilityConfig.from_dict(cfg) if isinstance(cfg, dict) else cfg
        self.memory = memory
        self.enable_hysteresis = enable_hysteresis
        self.enable_memory = enable_memory
        self.enable_preempt_recheck = enable_preempt_recheck
        self.preemption = PreemptionManager()
        self.active = None
        self._last = None
        self._missed_windows = set()

    def _threshold(self, task, best, now):
        src, dst = task.candidate.kind, best.kind
        costs = self.cfg.switch_costs
        cost = tol = 0.
        if self.enable_hysteresis:
            cost = costs.get((src, dst), costs.get(f"{src}->{dst}", costs.get("default", 0.)))
            if task.state == S.HOLD_ENGAGE:
                cost += self.cfg.engage_interrupt_cost
            tol = self.cfg.base_tol
        if self.enable_memory and not task.made_progress:
            cost += self.cfg.ping_pong_cost * self.memory.switch.ping_pong_penalty(src, dst, now)
        return cost, tol

    def step(self, now, candidates, events=(), active_progress=None):
        """Progress is a mapping of update_progress kwargs for the previous task.

        Pass all current candidates including the incumbent and paused choices.
        Event-only choices may instead be supplied in event.payload['candidate'].
        """
        if self._last is not None and now < self._last:
            raise ValueError("time moved backwards")
        self._last = now
        events = tuple(events)
        pool = {}
        for c in candidates:
            if c.key in pool:
                raise ValueError(f"duplicate candidate identity: {c.key}")
            pool[c.key] = c
        normal = {k for k, c in pool.items() if not c.meta.get("preempt_only")}
        for e in events:
            c = e.payload.get("candidate")
            if isinstance(c, Candidate):
                pool.setdefault(c.key, c)
        mgr, prev = self.preemption, self.active
        old = prev.candidate.key if prev else None
        notes = []
        mem = self.memory if self.enable_memory else None
        if mgr.event and old not in pool and isinstance(mgr.event.payload.get("candidate"), Candidate):
            pool[old] = prev.candidate
        if prev and prev.candidate != IDLE and not prev.terminal:
            progress = dict(active_progress or {})
            progress.setdefault("engaged_or_holding", prev.state == S.HOLD_ENGAGE)
            prev.update_progress(now, **progress)
            if prev.terminal:
                notes.append(prev.reason)
                if mem and prev.state == S.FAILED:
                    mem.task.record_failure((*prev.candidate.scope, prev.reason), now)

        rows = {k: assess(c, mem, now, self.cfg) for k, c in pool.items()}
        available = {k: row.candidate for k, row in rows.items() if row.score is not None}
        excluded = {}
        # Don't restart a cancelled window on the next tick. A new deadline or
        # a shorter, feasible ETA is fresh evidence and admits a new task.
        self._missed_windows = {(k, end) for k, end in self._missed_windows if end >= now}
        for key, end in self._missed_windows:
            candidate = available.get(key)
            if candidate and candidate.abs_deadline_s == end and now + candidate.eta_s > end:
                excluded[key] = "window_expired_after_preempt"
                del available[key]
        current = prev if prev and prev.candidate != IDLE else None
        if current and (current.terminal or old not in available):
            current.cancel("invalidated")
            excluded[old] = current.reason
            available.pop(old, None)
            current = None
        if current:
            current.candidate = available[old]
            current.abs_deadline_s = current.candidate.abs_deadline_s

        margin = None
        cost = tol = 0.

        def emit(task, reason):
            self.active = task
            key = task.candidate.key
            if mem and prev and old != key and IDLE not in (prev.candidate, task.candidate):
                mem.switch.record(prev.candidate.kind, task.candidate.kind, now, prev.made_progress)
            audit = []
            for k, row in rows.items():
                if k != key and not row.rejection:
                    why = "event_only" if k not in normal else "lower_or_equal_utility"
                    if reason in ("preempt", "takeover_active"):
                        why = reason
                    why = excluded.get(k, why)
                    row = replace(row, rejection=why)
                audit.append(row)
            record = DecisionRecord(now, old, key, reason, tuple(audit), margin,
                                    cost, tol, tuple(notes), task.state)
            return task, record

        def launch(candidate):
            return MissionTask(candidate, now, no_progress_s=self.cfg.no_progress_s).start(now)

        if mgr.event:
            if current and now < mgr.event.expires_at:
                return emit(current, "takeover_active")
            if current:
                current.cancel("takeover_expired")
                excluded[old] = current.reason
                available.pop(old, None)
            slot = mgr.slot
            current = mgr.finish(now, available, self.enable_preempt_recheck, notes)
            if slot and not current:
                paused_key = slot.task.candidate.key
                excluded[paused_key] = slot.task.reason
                available.pop(paused_key, None)
                if slot.task.reason == "window_expired_after_preempt":
                    self._missed_windows.add((paused_key, slot.task.abs_deadline_s))
            if current:
                current.resume(now)

        takeover = mgr.begin(now, events, current, available, notes)
        if takeover:
            return emit(launch(takeover), "preempt")

        options = [r for k, r in rows.items() if k in normal and k not in excluded
                   and r.score is not None]
        if not options:
            if current:
                current.cancel("unavailable")
            return emit(launch(IDLE), "no_valid_candidate")
        best = max(options, key=lambda r: r.score)
        reason = "highest_utility"
        if current:
            key = current.candidate.key
            if key == best.candidate.key:
                return emit(current, "incumbent_best")
            cost, tol = self._threshold(current, best.candidate, now)
            switch, margin = should_switch(current, rows[key].score, best.candidate,
                                           best.score, cost, tol)
            if not switch:
                excluded[best.candidate.key] = "below_threshold"
                return emit(current, "hysteresis")
            current.cancel("superseded")
            reason = "positive_margin"
        return emit(launch(best.candidate), reason)
