"""Task state computed exclusively from received protocol fields and public map."""
import math
import numpy as np
from rm_rl.waypoint.protocol27 import value,FIELD_INDEX
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_recovery.env import contains
from rm_rl.specialist7.tasks import interior_goal

BASE_DIM=334
GOAL_FIELDS=('task_chase','task_recovery','phase_acquire','phase_transit','phase_hold','phase_complete','phase_failed',
 'goal_dx','goal_dy','goal_x','goal_y','target_1','target_3','target_4','target_7','target_valid','target_age',
 'target_dx','target_dy','target_distance','preferred_range','elapsed','stagnation','inside_supply','hp_fraction','hp_valid',
 'route_available','motion_dx','motion_dy','remaining_budget','replans','goal_valid')
OBS_DIM=BASE_DIM+len(GOAL_FIELDS)


class Task:
    def __init__(self,kind,planner,now,budget=120.,target_slots=(1,3,4,7)):
        self.kind=kind;self.planner=planner;self.start=now;self.budget=budget
        self.target_slots=target_slots
        self.zone=next(z for z in planner.guard.arena['zones'] if z['id']=='red_supply')
        self.phase='acquire';self.goal=None;self.target=None;self.target_xy=None
        self.age=0.;self.target_valid=False;self.route_available=False;self.replans=0
        self.previous=None;self.motion=np.zeros(2);self.best=float('inf');self.last_progress=now;self.confirm=None;self.now=now
        self.inside=False;self.hp=None;self.last_update=None;self.failure=None

    def update(self,obs,now):
        if self.last_update==now:return
        self.last_update=now;self.now=now;p=localization(obs)
        self.motion=np.zeros(2) if p is None or self.previous is None else np.asarray(p)-self.previous
        self.previous=None if p is None else np.asarray(p)
        if self.phase=='failed':return
        hp=value(obs,'ally.7.hp');maximum=value(obs,'ally.7.max_hp')
        self.hp=None if hp is None or maximum is None or maximum<=0 else hp/maximum
        self.inside=p is not None and contains(p,self.zone)
        if p is None:self.route_available=False;return
        if self.kind=='recovery':
            if self.goal is None:
                center=np.asarray(self.zone['polygon']).mean(0)
                self.goal=center.astype(np.float32) if self.planner.safe.valid(center) else interior_goal(np.asarray(p),self.zone,self.planner.safe)
            self.phase='hold' if self.inside else 'transit'
            if self.inside and self.hp is not None and self.hp>=.8:
                if self.confirm is None:self.confirm=now
                if now-self.confirm>=2.:self.phase='complete'
            else:self.confirm=None
        else:
            valid=[]
            for slot in self.target_slots:
                xy=[value(obs,f'enemy.{slot}.{k}') for k in ('x','y')]
                if all(v is not None for v in xy) and value(obs,f'enemy.{slot}.alive')!=0:valid.append((slot,np.array(xy)))
            locked=next((xy for slot,xy in valid if slot==self.target),None)
            if locked is None:
                dead=self.target is not None and value(obs,f'enemy.{self.target}.alive')==0
                if self.target is None or dead or now-getattr(self,'last_seen',self.start)>6.:
                    self.target=None;self.target_xy=None;self.goal=None
                    if valid:self.target,locked=min(valid,key=lambda pair:math.dist(pair[1],p));self.best=float('inf');self.last_progress=now
            self.target_valid=locked is not None
            if locked is not None:
                self.last_seen=now;self.target_xy=locked
                self.age=float(obs[3*FIELD_INDEX[f'enemy.{self.target}.x']+2])*5.
            else:self.age=now-getattr(self,'last_seen',self.start)
            if self.target_xy is not None:
                delta=np.asarray(p)-self.target_xy;d=np.linalg.norm(delta)
                ideal=self.target_xy+delta/max(d,1e-6)*3.5
                from rm_rl.specialist7.boundary import repair
                safe=ideal if self.planner.safe.valid(ideal) else repair(ideal,p,self.planner.safe,2.)
                if safe is not None:self.goal=np.asarray(safe,np.float32)
                self.phase='hold' if d<=6.2 else 'transit'
            else:self.phase='acquire'
        if self.goal is not None:
            remaining=math.dist(p,self.goal)
            # A moving chase objective cannot prove progress by moving towards us.
            if self.kind=='recovery' and remaining<self.best-.20:
                self.best=remaining;self.last_progress=now
            elif self.kind=='chase':
                if not hasattr(self,'progress_reference'):
                    self.progress_reference=(np.asarray(p).copy(),self.goal.copy())
                reference,objective=self.progress_reference
                if math.dist(reference,objective)-math.dist(p,objective)>.20:
                    self.last_progress=now;self.progress_reference=(np.asarray(p).copy(),self.goal.copy())
            self.route_available=self.planner.waypoint(p,self.goal) is not None
        if now-self.start>=self.budget and self.phase!='complete':self.phase='failed';self.failure='absolute_timeout'
        if self.kind=='recovery' and not self.inside and now-self.last_progress>=24.:
            self.phase='failed';self.failure='no_net_progress'

    def vector(self):
        p=self.previous;goal=self.goal;target=self.target_xy;scale=np.array([28.,15.])
        relative=lambda xy:[0.,0.] if p is None or xy is None else list((np.asarray(xy)-p)/scale)
        result=[float(self.kind==k) for k in ('chase','recovery')]
        result += [float(self.phase==k) for k in ('acquire','transit','hold','complete','failed')]
        result += relative(goal)+([0.,0.] if goal is None else list(np.asarray(goal)/scale))
        result += [float(self.target==k) for k in (1,3,4,7)]
        result += [float(self.target_valid),min(1.,self.age/5.)]+relative(target)
        result += [0. if p is None or target is None else min(1.,math.dist(p,target)/32.),3.5/7.,
            min(1.,(self.now-self.start)/self.budget),min(1.,(self.now-self.last_progress)/24.),float(self.inside),
            self.hp or 0.,float(self.hp is not None),float(self.route_available),*(self.motion/5),
            max(0.,1.-(self.now-self.start)/self.budget),min(1.,self.replans/5),float(goal is not None)]
        assert len(result)==len(GOAL_FIELDS)
        return np.asarray(result,np.float32)

    def audit(self):
        return dict(kind=self.kind,phase=self.phase,target=self.target,goal=None if self.goal is None else self.goal.tolist(),
            elapsed=self.now-self.start,no_progress_s=self.now-self.last_progress,route_available=self.route_available,failure=self.failure)
