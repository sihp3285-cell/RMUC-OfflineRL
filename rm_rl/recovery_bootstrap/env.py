"""Small real-normal-respawn courses and protocol-only demonstration teacher."""
import math
import numpy as np
from rm_rl.specialist7.tasks import RecoveryEnv as Original,interior_goal
from rm_rl.specialist7.boundary import DestinationGuard
from rm_rl.continuous_recovery.env import distance,contains
from rm_rl.waypoint.protocol27 import value
from rm_rl.waypoint.radar import canonical_xy
from rm_rl.continuous.env import sentry
from .boundary import install


class RecoveryEnv(Original):
    def __init__(self,c,course='near'):
        self.course=course
        super().__init__(c,'near')

    def layout(self,seed):
        rng=np.random.default_rng(seed)
        lower,upper=(.7,1.5) if self.course=='edge' else (1.5,4.5)
        for _ in range(12000):
            # Flat approach below the supply polygon; its right edge borders
            # raised terrain, so narrowing the old near box cannot make edge tasks.
            p=rng.uniform([1.2,10.35],[3.3,11.05]) if self.course=='edge' else rng.uniform([3.85,10.3],[6.8,14.3])
            if not lower<=distance(p,self.supply)<=upper:continue
            if not self.guard.drill_valid(p) or self.guard.height(p)>.05:continue
            angle=rng.uniform(-math.pi,math.pi);q=p+3.3*np.array([math.cos(angle),math.sin(angle)])
            if self.guard.clear(p,q):return p,q
        raise RuntimeError('No physically injurable '+self.course+' layout')

    def reset(self,seed,side,phase=None):
        # Reject preparation spillover into healing rather than forge a weak HP.
        rejected=[]
        for attempt in range(8):
            actual_seed=seed+attempt*10000019
            try:row=super().reset(actual_seed,side)
            except AssertionError as exc:
                if 'Expected normal weak respawn' not in str(exc):raise
                rejected.append(actual_seed);continue
            r=sentry(self.frame,side);p=canonical_xy(r['x'],r['y'],side)
            if contains(p,self.supply) or r['hp']!=40. or not r['weak']:
                rejected.append(actual_seed);continue
            break
        else:raise RuntimeError('Cannot prepare ordinary weak respawn outside supply')
        self.preparation.update(requested_seed=seed,rejected_seeds=rejected,course=self.course,initial_distance_m=distance(p,self.supply))
        install(self,self.c)
        self.last_active=False
        return self.observation()


class Teacher:
    """The goal depends only on received XY and pre-match public geometry."""
    def __init__(self,arena,guard):
        self.zone=next(z for z in arena['zones'] if z['id']=='red_supply')
        self.guard=DestinationGuard(guard);self.goal=None

    def predict(self,obs):
        xy=[value(obs,'ally.7.'+k) for k in ('x','y')]
        if any(v is None for v in xy):return np.zeros(2,np.float32)
        if self.goal is None:self.goal=interior_goal(np.asarray(xy),self.zone,self.guard)
        return self.goal.copy()
