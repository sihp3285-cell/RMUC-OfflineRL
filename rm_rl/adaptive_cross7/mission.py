"""Received-state pursuit and withdrawal contract; no audit truth is read."""
import math
import numpy as np
import torch
from rm_rl.waypoint.protocol27 import value
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.model import decode
from rm_rl.goal_contract7.task import Task
from .support import enemies


class PursuitTask(Task):
    def __init__(self,planner,now,obs,slots=(7,),budget=80.):
        super().__init__('chase',planner,now,budget,slots)
        self.entry=localization(obs).copy();self.stage='pursue';self.withdraw_at=None;self.initial_target_hp=None
        self.arrived_since=None;self.locked_goal_target=None;self.reason=None;self.exit_goal=None

    def withdraw(self,now,reason):
        if self.stage=='withdraw':return
        self.stage='withdraw';self.withdraw_at=now;self.reason=reason
        self.target=None;self.target_xy=None;self.target_valid=False
        # Rejoin a reachable home-side engagement area. Returning to the exact
        # unrelated starting coordinate adds avoidable detours and cliff crossings.
        p=self.previous if self.previous is not None else self.entry
        points=self.planner.points
        eligible=points[(points[:,0]>=9.)&(points[:,0]<=12.9)&(points[:,1]>=2.)&(points[:,1]<=13.)]
        choices=[]
        for q in sorted(eligible,key=lambda q:math.dist(p,q))[:16]:
            route=self.planner.route(p,q)
            if route is not None:
                cost=sum(math.dist(a,b) for a,b in zip(route[:-1],route[1:]))+.05*math.dist(q,self.entry)
                choices.append((cost,q))
        self.exit_goal=np.asarray(min(choices,key=lambda pair:pair[0])[1],np.float32) if choices else self.entry.copy()
        self.goal=self.exit_goal.copy()
        self.best=float('inf');self.last_progress=now;self.phase='transit'

    def update(self,obs,now):
        if self.last_update==now:return
        if self.stage=='pursue':
            previous_target=self.target
            super().update(obs,now)
            hp=value(obs,f'enemy.{self.target}.hp') if self.target is not None else None
            if hp is not None and self.initial_target_hp is None:self.initial_target_hp=hp
            fraction=self.hp;ammo=value(obs,'ally.7.allowance')
            dead=previous_target is not None and value(obs,f'enemy.{previous_target}.alive')==0
            hit_signal=hp is not None and self.initial_target_hp is not None and self.initial_target_hp-hp>=160.
            if dead or (hit_signal and now-self.start>=8.) or now-self.start>=42.:
                self.withdraw(now,'target_resolved' if dead else 'received_hp_progress' if hit_signal else 'pursuit_budget')
            elif fraction is not None and fraction<.65 or ammo is not None and ammo<60:
                self.withdraw(now,'resource_margin')
            elif not self.target_valid and self.age>4.:
                self.withdraw(now,'target_stale')
            elif self.target_xy is not None and self.previous is not None:
                target=self.target_xy;p=self.previous
                if self.locked_goal_target is None or math.dist(target,self.locked_goal_target)>.8 or self.goal is None:
                    delta=np.asarray(p)-target;angle=math.atan2(delta[1],delta[0]);choices=[]
                    for offset in (0.,.45,-.45,.9,-.9,1.35,-1.35):
                        q=target+3.5*np.array([math.cos(angle+offset),math.sin(angle+offset)])
                        if not self.planner.safe.valid(q):continue
                        choices.append((math.dist(p,q)+abs(offset),q))
                    for _,q in sorted(choices,key=lambda pair:pair[0])[:4]:
                        if self.planner.route(p,q) is not None:
                            self.goal=np.asarray(q,np.float32);self.locked_goal_target=target.copy();break
                self.route_available=self.goal is not None and self.planner.route(p,self.goal) is not None
        else:
            self.last_update=now;self.now=now;p=localization(obs)
            self.motion=np.zeros(2) if p is None or self.previous is None else np.asarray(p)-self.previous
            self.previous=None if p is None else p.copy()
            self.hp=None;hp,mx=value(obs,'ally.7.hp'),value(obs,'ally.7.max_hp')
            if hp is not None and mx:self.hp=hp/mx
        if self.stage=='withdraw':
            self.goal=self.exit_goal.copy();self.target_valid=False;self.target_xy=None;self.target=None
            p=localization(obs)
            if p is not None:
                d=math.dist(p,self.exit_goal);self.route_available=self.planner.route(p,self.exit_goal) is not None
                if d<self.best-.2:self.best=d;self.last_progress=now
                if d<.8:
                    if self.arrived_since is None:self.arrived_since=now
                    self.phase='hold'
                    if now-self.arrived_since>=2.:self.phase='complete'
                else:self.arrived_since=None;self.phase='transit'
        if now-self.start>=self.budget and self.phase!='complete':self.phase='failed';self.failure='mission_budget'

    def audit(self):
        return {**super().audit(),'stage':self.stage,'entry':self.entry.tolist(),'exit_goal':None if self.exit_goal is None else self.exit_goal.tolist(),
                'withdraw_reason':self.reason,'return_requirement':'reachable_home_engagement_area'}


def cross_action(policy,env,obs,now,p,engaged,goal,driver):
    task=policy.cross_task
    if task is None:
        hp,mx,ammo=(value(obs,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
        danger=any((value(obs,'ally.outpost.enemy_control_'+k) or 0)>.5 for k in ('full','temporary'))
        candidates=[(slot,q) for slot,q in enemies(obs) if q[0]>=17. and math.dist(p,q)>6.2]
        if danger or engaged or now<max(policy.cross_cooldown,25.) or p[0]<8. or hp is None or not mx or hp/mx<.8 or ammo is None or ammo<150 or not candidates:return goal,driver
        outpost=env.guard.arena['outposts']['blue']
        if (value(obs,'enemy.outpost_hp') or 0)>0 and math.dist(p,outpost)<=7.:return goal,driver
        # Received health and travel cost distinguish a finishable retreating
        # target from a healthy front defender; no opponent-name/seed dispatch.
        slots=tuple(slot for slot,_ in sorted(candidates,key=lambda z:math.dist(p,z[1])+.02*(value(obs,f'enemy.{z[0]}.hp') or 400.)))
        from .navigation import CrossPlanner
        if not hasattr(policy,'cross_planner'):policy.cross_planner=CrossPlanner(env.guard,env.side,policy.c['lineup']['7'])
        task=PursuitTask(policy.cross_planner,now,obs,slots,budget=100.);task.update(obs,now)
        if slots and task.target!=slots[0]:
            task.target=slots[0];task.last_update=None;task.initial_target_hp=None;task.update(obs,now)
        if not task.route_available or task.goal is None:return goal,driver
        # Geometry is necessary, not a claim that every runtime route is proven.
        if task.planner.route(task.goal,p) is None:return goal,driver
        policy.cross_task=task;policy.cross_hidden.zero_();policy.cross_since=now
        policy.events.append(dict(time=now,kind='cross_started',target=task.target,goal=task.goal.tolist()))
    task.update(obs,now)
    if task.phase in ('complete','failed'):
        policy.events.append(dict(time=now,kind='cross_'+task.phase,reason=task.failure,stage=task.stage))
        # The old chase has shadowed every received observation during this
        # mission, so retain that up-to-date state rather than re-warm/reset it.
        policy.cross_task=None;policy.cross_cooldown=now+15.;return goal,driver
    if any((value(obs,'ally.outpost.enemy_control_'+k) or 0)>.5 for k in ('full','temporary')):task.withdraw(now,'received_home_threat')
    inp=np.concatenate([obs,task.vector()]).astype(np.float32)
    with torch.no_grad():dist,_,policy.cross_hidden=policy.cross_model(torch.from_numpy(inp)[None,None],policy.cross_hidden)
    # The command boundary must audit the same task as the actor.
    from .boundary import Boundary
    from .navigation import install_cross_executor
    if not isinstance(env.command,Boundary):
        previous=env.command;env.command=Boundary(policy.c,task)
        for name in ('filter','raw','rejected','previous_xy','previous_t'):setattr(env.command,name,getattr(previous,name))
    env.command.task=task;install_cross_executor(env)
    return decode(dist.mean[0,0].numpy(),inp),'cross_network_'+task.stage
