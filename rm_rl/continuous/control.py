"""Deployment-side state: no Arena snapshots or teacher task gates allowed here."""
import math
import numpy as np
from rm_rl.waypoint import protocol27 as protocol

SCALE = np.array([28., 15.], dtype=np.float32)
EXTRA_DIM = 16
OBS_DIM = protocol.FEATURE_DIM + EXTRA_DIM


class ContinuousFilter:
    def __init__(self, deadband=.25, confirm_s=.5, min_hold_s=1., cluster_radius=1.):
        self.deadband, self.confirm_s = deadband, confirm_s
        self.min_hold_s, self.cluster_radius = min_hold_s, cluster_radius
        self.current = self.pending = None
        self.since = self.pending_since = 0.

    def update(self, proposed, now):
        p = np.asarray(proposed, dtype=np.float32)
        if p.shape != (2,) or not np.isfinite(p).all():
            raise ValueError('invalid continuous coordinate')
        if self.current is None:
            self.current, self.since = p.copy(), now
        elif np.linalg.norm(p-self.current) <= self.deadband:
            self.pending = None
        else:
            if self.pending is None or np.linalg.norm(p-self.pending) > self.cluster_radius:
                self.pending, self.pending_since = p.copy(), now
            if now-self.pending_since+1e-8 >= self.confirm_s and now-self.since+1e-8 >= self.min_hold_s:
                self.current, self.since, self.pending = p.copy(), now, None
        return self.current.copy()


class CommandState:
    """All state is derived from received telemetry and this process's commands."""
    def __init__(self, filter_config):
        self.filter = ContinuousFilter(**filter_config)
        self.raw = np.zeros(2, np.float32)
        self.rejected = False
        self.previous_xy = None
        self.previous_t = None

    def vector(self, features, now):
        f = self.filter
        def coordinate(p):
            return [0., 0.] if p is None else list(2*np.asarray(p)/SCALE-1)
        x, y = (protocol.value(features, 'ally.7.'+k) for k in ('x', 'y'))
        xy = None if x is None or y is None else np.array([x, y], np.float32)
        delta = np.zeros(2) if xy is None or self.previous_xy is None else xy-self.previous_xy
        progress = 0.
        if xy is not None and self.previous_xy is not None and f.current is not None:
            progress = np.linalg.norm(self.previous_xy-f.current)-np.linalg.norm(xy-f.current)
        dt = 0. if self.previous_t is None else now-self.previous_t
        extra = [*coordinate(f.current), float(f.current is not None), min(1., (now-f.since)/10),
                 *coordinate(f.pending), float(f.pending is not None),
                 min(1., (now-f.pending_since)/2) if f.pending is not None else 0.,
                 *coordinate(self.raw), float(self.rejected), min(dt, 5.)/5,
                 *(delta/5), progress/5, float(xy is not None)]
        self.previous_xy, self.previous_t = xy, now
        return np.concatenate([np.clip(features[:protocol.FEATURE_DIM], -10, 10), extra]).astype(np.float32)


class MapGuard:
    """Static geometry check only. Rejects invalid points; never snaps to an anchor/grid.

    This is a conservative footprint check, not proof of traversability across all
    slopes or robot postures. The real path is still computed by the executor.
    """
    def __init__(self, arena, margin=.30):
        self.arena, self.margin = arena, margin
        walls = [w for w in arena['obstacles'] if 'roof' not in w.get('id', '')]
        walls += [w for w in arena['forbidden'] if w['kind'] in ('base','pad','highway','dart_station') or w.get('owner') not in (None,'red')]
        self.boxes = []
        for w in walls:
            a = w.get('rotation', 0)
            self.boxes.append((w['x']+w['w']/2, w['y']+w['h']/2,
                               w['w']/2+margin, w['h']/2+margin, math.cos(a), math.sin(a)))
        for x, y in arena['outposts'].values():
            self.boxes.append((x, y, .34+margin, .34+margin, 1., 0.))

    def valid(self, p):
        x, y = p
        if not np.isfinite(p).all() or not self.margin <= x <= 28-self.margin or not self.margin <= y <= 15-self.margin:
            return False
        for cx, cy, hw, hh, c, s in self.boxes:
            dx, dy = x-cx, y-cy
            if abs(c*dx+s*dy) <= hw and abs(-s*dx+c*dy) <= hh:
                return False
        return True

    def raster(self):
        # Input map discretization does not discretize the output action.
        grid = np.zeros((3, 30, 56), np.float32)
        for iy in range(30):
            for ix in range(56):
                p = (ix*.5+.25, iy*.5+.25)
                grid[0, iy, ix] = not self.valid(p)
                for z in self.arena['zones']:
                    if math.dist(p, (z['x'], z['y'])) <= z.get('radius', .5):
                        channel = 1 if z.get('owner') == 'red' else 2
                        grid[channel, iy, ix] = 1.
        return grid


def apply_goal(state, features, proposed, now, guard):
    """Returns canonical goal or None (no valid radar-local coordinate available)."""
    state.raw = np.asarray(proposed, dtype=np.float32)
    located = all(protocol.value(features, 'ally.7.'+k) is not None for k in ('x','y'))
    state.rejected = not guard.valid(state.raw)
    if not located:
        # Stale location never activates a native Arena strategic fallback.
        state.filter.pending = None
        return None
    if state.rejected:
        state.filter.pending = None
        return None if state.filter.current is None else state.filter.current.copy()
    return state.filter.update(state.raw, now)
