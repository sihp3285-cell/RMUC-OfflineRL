"""Candidate reversal confirmation. Static geometry remains the old boundary."""
import math
import numpy as np
from rm_rl.continuous.control import ContinuousFilter
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.specialist7.boundary import Boundary as Original


class IntentFilter(ContinuousFilter):
    def __init__(self,filter_config,confirmation):
        super().__init__(**filter_config)
        self.confirmation=confirmation;self.origin=None;self.emergency=False
        self.reverse_pending=None;self.reverse_since=None;self.suppressed=False

    def update(self,proposed,now):
        p=np.asarray(proposed,np.float32);self.suppressed=False
        reverse=False
        if self.current is not None and self.origin is not None and not self.emergency:
            a=self.current-self.origin;b=p-self.origin
            na,nb=np.linalg.norm(a),np.linalg.norm(b)
            reverse=bool(min(na,nb)>.6 and np.linalg.norm(p-self.current)>1. and np.dot(a,b)/(na*nb)<-.5)
        if reverse:
            if self.reverse_pending is None or np.linalg.norm(p-self.reverse_pending)>1.:
                self.reverse_pending=p.copy();self.reverse_since=now
            if now-self.reverse_since+1e-8<self.confirmation:
                self.suppressed=True;return self.current.copy()
        self.reverse_pending=None;self.reverse_since=None
        return super().update(p,now)


class Boundary(Original):
    def __init__(self,filter_config,config,confirmation=1.):
        super().__init__(filter_config,config)
        self.filter=IntentFilter(filter_config,confirmation)
        self.last_progress=None;self.previous_location=None

    def apply(self,features,proposed,now,guard):
        origin=localization(features)
        if self.last_progress is None:self.last_progress=now
        if origin is not None and self.previous_location is not None and math.dist(origin,self.previous_location)>.1:self.last_progress=now
        self.previous_location=origin
        self.filter.origin=origin
        self.filter.emergency=bool(origin is None or not guard.valid(origin) or now-self.last_progress>=3.)
        goal=super().apply(features,proposed,now,guard)
        self.last['reverse_suppressed']=self.filter.suppressed
        return goal


def install(env,c):
    if c.get('execution')!='intent':return
    env.command=Boundary(c['hysteresis'],c['boundary'],c['reverse_confirmation_s'])
    env.last_active=False
