"""All runtime decisions use received fields, public geometry and local history."""
from collections import deque
import math
import numpy as np
import torch
from rm_rl.waypoint.protocol27 import value, FIELD_INDEX
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.model import decode
from rm_rl.goal_contract7.model import load
from rm_rl.goal_contract7.task import Task
from rm_rl.goal_contract7.boundary import Boundary
from rm_rl.specialist7.policy import Controller as Base
from rm_rl.recovery_supervisor7.resources import ResourceDemand
from rm_rl.recovery_supervisor7.tasks import SupplyTask, ReturnTask


def enemies(obs):
    rows=[]
    for slot in (1,3,4,7):
        xy=[value(obs,f'enemy.{slot}.{k}') for k in ('x','y')]
        age=max(float(obs[3*FIELD_INDEX[f'enemy.{slot}.{k}']+2])*5 for k in ('x','y'))
        if all(v is not None for v in xy) and value(obs,f'enemy.{slot}.alive')!=0 and age<=1.5:
            rows.append((slot,np.asarray(xy,float)))
    return rows


class ConditionalDemand(ResourceDemand):
    def __init__(self,c):
        super().__init__(**c.get('resource_demand',{}));self.wait=float(c.get('ammo_wait_s',8.))
        self.zero_since=None;self.last_hp=None;self.pressure_until=0.;self.waiting=False

    def update(self,obs,now):
        hp,mx,ammo=(value(obs,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
        if hp is not None and self.last_hp is not None and hp<self.last_hp-8:self.pressure_until=now+4.
        self.last_hp=hp;self.waiting=False
        zero=ammo is not None and ammo<=0 and value(obs,'ally.7.alive')!=0
        if not zero:self.zero_since=None
        elif self.zero_since is None:self.zero_since=now
        if zero and not self.active and mx and hp is not None and hp/mx>=.65 and now>=self.pressure_until and now-self.zero_since<self.wait:
            obs=obs.copy();obs[3*FIELD_INDEX['ally.7.allowance']+1]=0.;self.waiting=True
        return super().update(obs,now)

    def audit(self):
        return {**super().audit(),'remote_replenish_wait':self.waiting,'zero_since':self.zero_since}


class Controller(Base):
    def __init__(self,c,handoff=True,cross_checkpoint=None):
        super().__init__(c,'candidate',recovery=c['current_recovery'])
        self.models['recovery']=load(c['candidate_recovery'])[0]
        self.demand=ConditionalDemand(c);self.task=None;self.bridge=None;self.previous_driver=None
        self.handoff=handoff;self.history=deque(maxlen=8);self.events=[];self.action_source='initial'
        self.danger_since=None;self.defense_cooldown=0.;self.resume_until=-1.;self.last_position=None;self.last_motion=0.
        self.cross_model=load(cross_checkpoint)[0] if cross_checkpoint else None
        self.cross_hidden=torch.zeros(1,c['hidden']);self.cross_task=None;self.cross_since=None;self.cross_cooldown=0.

    def engaged_geometry(self,obs,planner,p):
        # Geometric possibility is a conservative hint, not proof of firing/hits.
        return any(math.dist(p,q)<=6.2 and planner.segment(p,q,True) for _,q in enemies(obs))

    def _warm(self):
        self.h['chase'].zero_()
        if self.handoff and self.history:
            with torch.no_grad():
                _,_,self.h['chase']=self.models['chase'](torch.from_numpy(np.stack(self.history))[:,None],self.h['chase'])

    def predict(self,env,row,defense_goal=None):
        obs=row['obs'][:334];now=float(env.frame['time']);p=localization(obs)
        recovering=self.demand.update(obs,now)
        if not row['decision_active']:
            for h in self.h.values():h.zero_()
            self.cross_hidden.zero_();self.history.clear();self.previous_mode=None;self.bridge=None;self.cross_task=None
            self.action_source='inactive';return np.zeros(2,np.float32)
        danger=any((value(obs,'ally.outpost.enemy_control_'+k) or 0)>.5 for k in ('full','temporary'))
        if danger and self.danger_since is None:self.danger_since=now
        if not danger:self.danger_since=None
        engaged=self.engaged_geometry(obs,env.planner,p)
        if self.last_position is None or math.dist(p,self.last_position)>.25:
            self.last_position=np.asarray(p).copy();self.last_motion=now
        if recovering:
            if self.bridge:self.events.append(dict(time=now,kind='defense_interrupted_by_resources'))
            self.bridge=None;desired='recovery'
        else:
            if self.demand.completed:self.resume_until=now+35.
            # Cancel when the received control situation has resolved; do not
            # turn a completed supply task into an unconditional detour.
            if self.bridge and not danger:self.events.append(dict(time=now,kind='defense_threat_resolved'));self.bridge=None
            if self.bridge:
                self.bridge.update(obs,now)
                if self.bridge.phase in ('failed','complete'):
                    self.events.append(dict(time=now,kind='defense_'+self.bridge.phase,reason=self.bridge.failure))
                    self.bridge=None;self.defense_cooldown=now+18.
            hp,mx,ammo=(value(obs,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
            home=next(z for z in env.planner.guard.arena['zones'] if z['id']=='red_outpost')
            nearby=any(math.dist(q,[home['x'],home['y']])<=4. for _,q in enemies(obs))
            eligible=self.danger_since is not None and now-self.danger_since>=3. and now>=self.defense_cooldown and (self.demand.completed or (nearby and now-self.danger_since>=8.))
            if not self.bridge and eligible and hp is not None and mx and hp/mx>=.55 and ammo is not None and ammo>=60 and not engaged:
                self.bridge=ReturnTask(env.planner,now,obs)
                self.events.append(dict(time=now,kind='defense_started',goal=None if self.bridge.fixed is None else self.bridge.fixed.tolist()))
            desired='return' if self.bridge else 'chase'
        entry=desired!=self.previous_mode or row['rnn_reset']
        if desired!=self.mode:self.mode=desired;self.switches+=1;self.since=now
        if entry:
            self.task=SupplyTask(env.planner,now,self.demand) if desired=='recovery' else self.bridge if desired=='return' else Task('chase',env.planner,now,1e9,())
            if desired in self.h:self.h[desired].zero_()
            if desired=='chase':self._warm();self.last_motion=now;self.last_position=np.asarray(p).copy()
        self.previous_mode=desired;self.task.update(obs,now)
        if not isinstance(env.command,Boundary):
            previous=env.command;env.command=Boundary(self.c,self.task)
            for name in ('filter','raw','rejected','previous_xy','previous_t'):setattr(env.command,name,getattr(previous,name))
        env.command.task=self.task
        if desired=='return':driver='conditional_defense';goal=self.task.goal
        elif desired=='recovery' and self.demand.ready:driver='confirm_completion';goal=self.task.goal
        elif desired=='recovery' and self.demand.ammunition_only:driver='conditional_ammo_supply';goal=self.task.goal
        else:
            driver='recovery_network' if desired=='recovery' else 'chase_network'
            if driver!=self.previous_driver and desired=='recovery':self.h[desired].zero_()
            inp=np.concatenate([obs,self.task.vector()]).astype(np.float32) if desired=='recovery' else obs
            with torch.no_grad():dist,_,self.h[desired]=self.models[desired](torch.from_numpy(inp)[None,None],self.h[desired])
            goal=decode(dist.mean[0,0].numpy(),inp)
        if desired=='chase' and self.handoff and now<=self.resume_until and now-self.last_motion>=8. and not engaged and goal is not None and math.dist(p,goal)>1.3:
            candidates=sorted(enemies(obs),key=lambda z:math.dist(p,z[1]))
            if candidates:
                target=candidates[0][1];d=np.asarray(p)-target;mission=target+d/max(np.linalg.norm(d),1e-6)*3.5
                if env.planner.safe.valid(mission):
                    hint=env.planner.waypoint(p,mission)
                    if hint is not None:
                        goal=hint;driver='bounded_reengage';self.events.append(dict(time=now,kind=driver,goal=goal.tolist()))
        if self.cross_model is not None and desired=='chase':
            goal,driver=self.cross_action(env,obs,now,p,engaged,goal,driver)
        self.previous_driver=driver;self.action_source=driver;self.history.append(obs.copy())
        return np.asarray(p if goal is None else goal,np.float32)

    def cross_action(self,env,obs,now,p,engaged,goal,driver):
        # Populated by the independently qualified cross-field module only.
        from .mission import cross_action
        return cross_action(self,env,obs,now,p,engaged,goal,driver)

    def audit(self):
        return dict(action_source=self.action_source,resource=self.demand.audit(),handoff=self.handoff,
                    memory_history=len(self.history),cross_active=self.cross_task is not None)
