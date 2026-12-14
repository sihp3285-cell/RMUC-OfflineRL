"""Bounded public-coordinate ingress; the pursuit network sees a qualified start."""
import math
import numpy as np
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.waypoint.protocol27 import value
from .mission import PursuitTask


class IngressTask(PursuitTask):
    def __init__(self,planner,now,obs,target,goal,budget=25.):
        super().__init__(planner,now,obs,(target,),budget)
        self.stage='ingress';self.target=target;self.fixed=np.asarray(goal,np.float32);self.goal=self.fixed.copy()
        self.arrived_since=None;self.best_remaining=float('inf')

    def update(self,obs,now):
        if self.last_update==now:return
        if self.stage=='withdraw':return PursuitTask.update(self,obs,now)
        self.last_update=now;self.now=now;p=localization(obs)
        self.motion=np.zeros(2) if p is None or self.previous is None else p-self.previous
        self.previous=None if p is None else p.copy();self.goal=self.fixed.copy()
        hp,mx,ammo=(value(obs,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
        self.hp=None if hp is None or not mx else hp/mx
        if self.hp is not None and self.hp<.65 or ammo is not None and ammo<60:
            self.withdraw(now,'ingress_resource_margin');return
        if value(obs,f'enemy.{self.target}.alive')==0:self.phase='failed';self.failure='ingress_target_already_resolved';return
        xy=[value(obs,f'enemy.{self.target}.{k}') for k in ('x','y')]
        self.target_valid=all(x is not None for x in xy);self.target_xy=np.array(xy) if self.target_valid else None
        if p is not None:
            route=self.planner.route(p,self.fixed);self.route_available=route is not None
            remaining=float('inf') if route is None else sum(math.dist(a,b) for a,b in zip(route[:-1],route[1:]))
            if remaining<self.best_remaining-.25:self.best_remaining=remaining;self.last_progress=now
            if math.dist(p,self.fixed)<.8:
                if self.arrived_since is None:self.arrived_since=now
                self.phase='hold'
                if now-self.arrived_since>=1.:self.phase='complete'
            else:self.arrived_since=None;self.phase='transit'
        if now-self.start>=self.budget:self.phase='failed';self.failure='ingress_budget'
        elif now-self.last_progress>=8.:self.phase='failed';self.failure='ingress_no_route_progress'

    def audit(self):return {**super().audit(),'purpose':'bounded_ingress_before_far_expert','fixed_ingress':self.fixed.tolist()}
