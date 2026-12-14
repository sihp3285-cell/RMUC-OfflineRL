"""Bounded received-state failure feedback for a single pursuit contract."""
from collections import deque
import math
import numpy as np
from rm_rl.waypoint.protocol27 import value
from rm_rl.continuous_scratch.boundary import localization
from .mission import PursuitTask


class PursuitTaskV2(PursuitTask):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.positions=deque(maxlen=10);self.best_target_hp=None
        self.combat_progress_at=self.start;self.feedback_at=-100.;self.feedback_until=-1.;self.feedback_goal=None
        self.failed_goals=[];self.home_arrived=None;self.feedback_reason=None

    def update(self,obs,now):
        if self.last_update==now:return
        super().update(obs,now);p=localization(obs)
        if p is None or self.phase in ('failed','complete'):return
        self.positions.append((now,p.copy()))
        if self.stage=='withdraw':
            hp,mx=value(obs,'ally.7.hp'),value(obs,'ally.7.max_hp')
            home=9.<=p[0]<=12.9 and 2.<=p[1]<=13. and self.planner.safe.valid(p) and hp is not None and mx and hp/mx>=.55
            if home:
                if self.home_arrived is None:self.home_arrived=now
                if now-self.home_arrived>=2.:self.phase='complete'
            else:self.home_arrived=None
            return
        hp=value(obs,f'enemy.{self.target}.hp') if self.target is not None else None
        if hp is not None and (self.best_target_hp is None or hp<self.best_target_hp-1):self.best_target_hp=hp;self.combat_progress_at=now
        recent=[q for t,q in self.positions if now-t<=6.]
        stationary=len(recent)>=6 and max(math.dist(p,q) for q in recent)<.4
        close=self.target_xy is not None and math.dist(p,self.target_xy)<=7.
        stationary=stationary and (not close or now-self.combat_progress_at>=6.)
        ineffective=close and now-self.combat_progress_at>=8.
        if self.feedback_goal is not None and now<self.feedback_until:
            self.goal=self.feedback_goal.copy();self.route_available=self.planner.route(p,self.goal) is not None;return
        if self.replans>=3 or now-self.feedback_at<8. or not (stationary or ineffective) or self.target_xy is None:return
        if self.goal is not None:self.failed_goals.append(self.goal.copy())
        target=self.target_xy;angle=math.atan2(p[1]-target[1],p[0]-target[0]);choices=[]
        for radius in (3.5,5.2):
            for offset in (0.,.65,-.65,1.3,-1.3,2.,-2.,math.pi):
                q=target+radius*np.array([math.cos(angle+offset),math.sin(angle+offset)])
                if not self.planner.safe.valid(q) or any(math.dist(q,bad)<1.8 for bad in self.failed_goals):continue
                route=self.planner.route(p,q)
                if route is None:continue
                cost=sum(math.dist(a,b) for a,b in zip(route[:-1],route[1:]))+.5*abs(offset)
                choices.append((cost,q))
        if choices:
            self.feedback_goal=np.asarray(min(choices,key=lambda z:z[0])[1],np.float32)
            self.goal=self.feedback_goal.copy();self.feedback_until=now+8.;self.feedback_at=now;self.replans+=1
            self.feedback_reason='movement_stagnation' if stationary else 'received_target_hp_stagnation'
            self.route_available=True;self.last_progress=now

    def audit(self):return {**super().audit(),'replans':self.replans,'feedback_reason':self.feedback_reason,'feedback_until':self.feedback_until,'home_region_dwell_since':self.home_arrived}
