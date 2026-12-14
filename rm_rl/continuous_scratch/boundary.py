"""Received-telemetry command boundary; no simulator truth or tactical anchors."""
import math
import numpy as np
from rm_rl.continuous.control import CommandState
from rm_rl.waypoint import protocol27 as protocol


def localization(features):
    xy = [protocol.value(features, 'ally.7.' + k) for k in ('x', 'y')]
    return None if any(v is None for v in xy) else np.asarray(xy, np.float64)


def invalid_reason(point, guard):
    p = np.asarray(point)
    if p.shape != (2,) or not np.isfinite(p).all():
        return 'nonfinite_or_shape'
    if not guard.margin <= p[0] <= 28 - guard.margin or not guard.margin <= p[1] <= 15 - guard.margin:
        return 'field_margin'
    return 'obstacle' if not guard.valid(p) else None


def project(point, origin, guard, max_distance=1.5):
    """Repair an invalid endpoint, never restrict a valid distant destination.

    Clip field margins, then look back toward the RECEIVED origin for the first
    legal endpoint. This is a continuous local correction, not a waypoint menu
    or a claim about the navigability of the entire route.
    """
    raw = np.asarray(point, np.float64)
    if raw.shape != (2,) or not np.isfinite(raw).all():
        return None
    candidate = np.clip(raw, [guard.margin + 1e-4] * 2,
                        [28 - guard.margin - 1e-4, 15 - guard.margin - 1e-4])
    if math.dist(raw, candidate) > max_distance:
        return None
    if guard.valid(candidate):
        return candidate.astype(np.float32)
    delta = np.asarray(origin) - candidate
    distance = float(np.linalg.norm(delta))
    if distance < 1e-8:
        return None
    limit = min(distance, max_distance)
    previous = candidate
    for d in np.linspace(0., limit, max(2, int(math.ceil(limit / .05)) + 1))[1:]:
        p = candidate + delta / distance * d
        if math.dist(raw, p) > max_distance:
            break
        if guard.valid(p):
            # Refine on this continuous segment, keeping the known legal side.
            bad, good = previous, p
            for _ in range(10):
                midpoint = (bad + good) / 2
                if guard.valid(midpoint): good = midpoint
                else: bad = midpoint
            safe = good.astype(np.float32)
            return safe if guard.valid(safe) else p.astype(np.float32)
        previous = p
    return None


def legality_cost(goals, guard, clearance=.05):
    """Differentiable map constraint, with no tactical destination labels."""
    import torch
    lo=goals.new_tensor([guard.margin+clearance]*2)
    hi=goals.new_tensor([28-guard.margin-clearance,15-guard.margin-clearance])
    cost=(torch.relu(lo-goals).square()+torch.relu(goals-hi).square()).sum(-1)
    if guard.boxes:
        boxes=goals.new_tensor(guard.boxes)
        delta=goals[...,None,:]-boxes[:,:2]
        x=boxes[:,4]*delta[...,0]+boxes[:,5]*delta[...,1]
        y=-boxes[:,5]*delta[...,0]+boxes[:,4]*delta[...,1]
        penetration=torch.minimum(boxes[:,2]+clearance-x.abs(),boxes[:,3]+clearance-y.abs()).clamp_min(0)
        cost=cost+penetration.square().sum(-1)
    return cost


class Boundary(CommandState):
    def __init__(self, filter_config, config):
        super().__init__(filter_config)
        self.config = config
        self.last = {}

    def apply(self, features, proposed, now, guard):
        request = np.asarray(proposed, np.float32)
        self.raw = request if request.shape==(2,) and np.isfinite(request).all() else np.zeros(2,np.float32)
        origin = localization(features)
        self.rejected = False
        self.last = dict(active=origin is not None, raw_invalid=False,
                         projected=False, unresolved=False, correction_m=0., reason='accepted')
        if origin is None:
            self.filter.pending = None
            self.last['reason'] = 'missing_localization'
            return None
        reason = invalid_reason(request, guard)
        self.last.update(raw_invalid=reason is not None, reason=reason or 'accepted')
        destination = request
        if reason:
            destination = project(request, origin, guard, self.config.get('max_projection_m', 1.5))
            if destination is None:
                self.filter.pending = None
                self.rejected = True
                self.last['unresolved'] = True
                current = self.filter.current
                return None if current is None or not guard.valid(current) else current.copy()
            self.last.update(projected=True, correction_m=float(np.linalg.norm(destination-self.raw)))
        return self.filter.update(destination, now)
