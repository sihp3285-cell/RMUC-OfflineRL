"""Publish the radar's one certified command without a second goal rewrite."""
import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.goal_contract7.boundary import Boundary


class PublishedBoundary(Boundary):
    def __init__(self, config, task, selector):
        super().__init__(config, task)
        self.selector = selector

    def apply(self, features, proposed, now, guard):
        origin = localization(features)
        self.last = dict(task_override=False, route_hint=False, task_failed=self.task.phase=='failed',
                         raw_invalid=False, unresolved=False, projected=False, correction_m=0.)
        target = proposed if origin is not None and self.task.phase != 'failed' else None
        if target is None or not self.selector.agrees(origin, target):
            self.filter.current = self.filter.pending = None
            self.last['reason'] = 'radar_withdrew_target'
            return None
        position = np.asarray(target, np.float32).copy()
        if self.filter.current is None or not np.array_equal(self.filter.current, position):
            self.filter.since = now
        self.filter.current = position
        self.filter.pending = None
        self.raw = position
        self.rejected = False
        self.last['reason'] = 'confirmed_publication'
        return position.copy()
