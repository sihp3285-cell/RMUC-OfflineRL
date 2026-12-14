import math
import numpy as np
from rm_rl.goal_contract7.task import Task
from rm_rl.continuous_recovery.env import contains
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.specialist7.tasks import interior_goal


class SupplyTask(Task):
    def __init__(self,planner,now,demand):
        super().__init__('recovery',planner,now,120.,());self.demand=demand;self.supply_goal=None

    def update(self,obs,now):
        # Restore the real mission goal after a transient completion-confirmation
        # hold. The original absolute task start/deadline is retained.
        if self.supply_goal is not None:self.goal=self.supply_goal.copy()
        super().update(obs,now)
        if self.supply_goal is None and self.goal is not None:self.supply_goal=self.goal.copy()
        if self.phase=='failed':return
        if self.demand.active:
            self.phase='hold' if self.inside else 'transit';self.confirm=None
            if self.demand.ready:
                p=localization(obs)
                if p is not None and self.planner.safe.valid(p):self.goal=np.asarray(p,np.float32);self.phase='hold'

    def audit(self):return {**super().audit(),'resource_demand':self.demand.audit()}


class ReturnTask(Task):
    """One bounded return to a publicly known contested control region."""
    def __init__(self,planner,now,obs):
        super().__init__('chase',planner,now,40.,());self.purpose='return_to_contested_outpost';self.arrived_since=None
        self.zone=next(z for z in planner.guard.arena['zones'] if z['id']=='red_outpost')
        p=localization(obs);self.fixed=None
        if p is not None:
            # The outpost body occupies much of its card polygon. Returning to
            # defend it must not assume that a safe polygon interior exists.
            center=np.array([self.zone['x'],self.zone['y']])
            distance=np.linalg.norm(planner.points-center,axis=1)
            ids=np.flatnonzero(distance<=2.)
            choices=[planner.points[i] for i in sorted(ids,key=lambda i:distance[i])[:24]]
            legal=[]
            for goal in choices:
                if not planner.safe.valid(goal):continue
                route=planner.route(p,goal)
                if route is not None:legal.append((sum(math.dist(a,b) for a,b in zip(route[:-1],route[1:]))+.5*math.dist(goal,center),goal))
            if legal:self.fixed=np.asarray(min(legal,key=lambda x:x[0])[1],np.float32)
        if self.fixed is None:self.phase='failed';self.failure='return_route_unavailable'

    def update(self,obs,now):
        if self.last_update==now:return
        super().update(obs,now)
        if self.phase=='failed' or self.fixed is None:return
        self.goal=self.fixed.copy();p=localization(obs)
        if p is None:return
        remaining=math.dist(p,self.goal)
        if remaining<self.best-.2:self.best=remaining;self.last_progress=now
        inside=remaining<=.45
        if inside:
            if self.arrived_since is None:self.arrived_since=now
            self.phase='hold'
            if now-self.arrived_since>=3.:self.phase='complete'
        else:self.arrived_since=None;self.phase='transit'
        self.route_available=self.planner.route(p,self.goal) is not None
        if not inside and now-self.last_progress>=12.:self.phase='failed';self.failure='return_no_progress'

    def audit(self):return {**super().audit(),'kind':'return','purpose':self.purpose,'arrived':self.arrived_since is not None}
