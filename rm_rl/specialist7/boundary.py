"""Continuous local endpoint repair with a stopping-tolerance safety margin."""
import math
import numpy as np
from rm_rl.continuous.control import CommandState
from rm_rl.continuous_scratch.boundary import localization, invalid_reason


class DestinationGuard:
    def __init__(self, guard, clearance=.10):
        self.margin = guard.margin + clearance
        self.boxes = [(x,y,w+clearance,h+clearance,c,s) for x,y,w,h,c,s in guard.boxes]

    def valid(self, point):
        x, y = point
        if not np.isfinite(point).all() or not self.margin <= x <= 28-self.margin or not self.margin <= y <= 15-self.margin: return False
        return all(abs(c*(x-cx)+s*(y-cy)) > w or abs(-s*(x-cx)+c*(y-cy)) > h for cx,cy,w,h,c,s in self.boxes)


def repair(point, origin, guard, budget=1.5):
    raw = np.asarray(point, np.float64)
    if raw.shape != (2,) or not np.isfinite(raw).all(): return None
    clip = lambda p: np.clip(p, [guard.margin+1e-3]*2, [28-guard.margin-1e-3,15-guard.margin-1e-3])
    candidates = [clip(raw)]; visited = set(); legal = []
    for _ in range(5):
        following = []
        for p in candidates:
            key = tuple(np.round(p, 5))
            if key in visited or math.dist(p, raw) > budget+1e-8: continue
            visited.add(key)
            if guard.valid(p): legal.append(p); continue
            for cx,cy,w,h,c,s in guard.boxes:
                dx,dy=p-[cx,cy]; x,y=c*dx+s*dy,-s*dx+c*dy
                if abs(x)>w or abs(y)>h: continue
                for xx,yy in ((-w-.002,y),(w+.002,y),(x,-h-.002),(x,h+.002)):
                    q=clip(np.array([cx+c*xx-s*yy,cy+s*xx+c*yy])); following.append(q)
        candidates=sorted(following,key=lambda p:(math.dist(p,raw),math.dist(p,origin)))[:64]
        if not candidates: break
    if not legal: return None
    result = min(legal, key=lambda p:(math.dist(p,raw),math.dist(p,origin))).astype(np.float32)
    return result if guard.valid(result) and math.dist(result,raw)<=budget+1e-5 else None


class Boundary(CommandState):
    def __init__(self, filter_config, config):
        super().__init__(filter_config); self.config=config; self.last={}
        self.reject_since=None; self.last_origin=None

    def apply(self, features, proposed, now, guard):
        request=np.asarray(proposed,np.float32); origin=localization(features)
        self.raw=request if request.shape==(2,) and np.isfinite(request).all() else np.zeros(2,np.float32)
        self.rejected=False
        self.last=dict(active=origin is not None,raw_invalid=False,projected=False,unresolved=False,
                       correction_m=0.,reason='accepted',escape=False,origin_invalid=False)
        if origin is None: self.filter.pending=None; self.last['reason']='missing_localization'; return None
        safe=DestinationGuard(guard,self.config.get('arrival_clearance_m',.10))
        reason=invalid_reason(request,safe)
        self.last.update(raw_invalid=reason is not None,reason=reason or 'accepted',origin_invalid=not guard.valid(origin))
        destination=request if reason is None else repair(request,origin,safe,self.config.get('max_projection_m',1.5))
        if destination is None:
            self.rejected=True; self.last['unresolved']=True
            if self.reject_since is None:self.reject_since=now
            current=self.filter.current
            if self.last['origin_invalid'] or now-self.reject_since>=3.:
                destination=repair(origin,origin,safe,self.config.get('max_projection_m',1.5))
                if destination is not None:self.last['escape']=True
            if destination is None:
                self.filter.pending=None
                return current.copy() if current is not None and safe.valid(current) and math.dist(origin,current)>.15 and now-self.reject_since<3. else None
        else:self.reject_since=None
        self.last.update(projected=reason is not None,correction_m=float(np.linalg.norm(destination-self.raw)))
        if self.last['escape'] or self.last['origin_invalid']:
            # Emergency geometric exit must not retain an already reached target.
            self.filter.current=None; self.filter.pending=None
        result=self.filter.update(destination,now)
        if not safe.valid(result):raise AssertionError('Unsafe effective destination')
        return result
