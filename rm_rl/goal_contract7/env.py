"""Native physical skills, expanded starts, and protocol-only goal conditions."""
from collections import Counter
import math
import numpy as np
from rm_rl.specialist7.tasks import RecoveryEnv as NativeRecovery
from rm_rl.specialist7.chase import ChaseEnv as NativeChase
from rm_rl.continuous.env import sentry
from rm_rl.continuous_recovery.env import distance,contains
from rm_rl.waypoint.radar import canonical_xy
from rm_rl.continuous_scratch.boundary import localization
from .navigation import Planner,install_executor
from .boundary import Boundary
from .task import Task,BASE_DIM


class GoalMixin:
    task=None

    def observation(self):
        row=super().observation()
        return self.extend(row)

    def extend(self,row):
        if self.task is None:return row
        self.task.update(row['obs'][:BASE_DIM],float(self.frame['time']))
        row['obs']=np.concatenate([row['obs'][:BASE_DIM],self.task.vector()]).astype(np.float32)
        return row

    def prepare_goal(self,row,kind):
        self.planner=Planner(self.guard,self.side,self.c['lineup']['7'])
        self.task=Task(kind,self.planner,self.frame['time'],120. if kind=='recovery' else 60.,(7,))
        self.execution_counts=Counter();self.command=Boundary(self.c,self.task)
        if self.c.get('candidate_execution',True):install_executor(self)
        self.last_base_obs=row['obs'][:BASE_DIM].copy()
        return self.extend(row)

    def step(self,goal,trace=False):
        row=super().step(goal,trace)
        for k in ('task_override','route_hint','route_unavailable','task_failed'):
            self.execution_counts[k]+=bool(self.command.last.get(k))
        if self.task.phase=='failed' and not row['done']:
            row.update(done=True,terminated=True,truncated=False)
        if trace:
            row['trace'].update(task=self.task.audit(),raw_goal=np.asarray(goal).tolist(),
                enemy_positions=[dict(slot=r['slot'],xy=list(canonical_xy(r['x'],r['y'],self.side)),hp=r['hp'])
                    for r in self.frame['robots'] if r['team']==self.other and int(r['slot']) in (1,3,4,7)])
        if row['done']:row['episode']=self.summary()
        return row

    def summary(self):
        result=super().summary()
        result.update(task=self.task.audit() if self.task else None,execution_counts=dict(getattr(self,'execution_counts',{})),
            course=self.course,actual_initial_xy=self.actual_initial_xy,initial_course_distance_m=self.initial_course_distance,
            oracle_actor_inputs=False)
        if self.task and self.task.kind=='recovery':result['normal_respawn_only']=not self.preparation.get('injury_only',False)
        return result

    def teacher_goal(self):
        if self.task.goal is None:
            p=localization(self.features)
            return np.asarray([0.,0.] if p is None else p,np.float32)
        return self.task.goal.copy()


class RecoveryEnv(GoalMixin,NativeRecovery):
    def __init__(self,c,course='near'):
        self.course=course;super().__init__(c,'near');self.sampling_planner=Planner(self.guard)

    def layout(self,seed):
        rng=np.random.default_rng(seed);lo,hi={'near':(.7,4.),'mid':(4.,9.),'far':(9.,24.)}[self.course]
        zonecenter=np.asarray([self.supply['x'],self.supply['y']])
        for _ in range(16000):
            p=rng.uniform([.65,.65],[27.35,14.35])
            if not self.sampling_planner.safe.valid(p) or not lo<=distance(p,self.supply)<hi:continue
            # No flat-height restriction. Retain infeasible physical attempts in receipts.
            if self.sampling_planner.nearest(p) is None:continue
            a=rng.uniform(-math.pi,math.pi);q=p+rng.uniform(2.,3.8)*np.array([math.cos(a),math.sin(a)])
            if not self.sampling_planner.safe.valid(q):continue
            if abs(self.guard.height(p)-self.guard.height(q))>.03:continue
            if not self.sampling_planner.segment(p,q):continue
            return p,q
        raise RuntimeError('No physically injurable '+self.course+' layout')

    def reset(self,seed,side,phase=None):
        self.task=None;rejected=[]
        injury=seed%4==1;self.injury_target_hp=(80.,120.,160.)[(seed//4)%3]
        for attempt in range(4):
            actual=seed+attempt*10000019
            try:
                if injury:
                    from .preparation import reset_injured
                    row=reset_injured(self,actual,side)
                else:row=super().reset(actual,side)
            except AssertionError as exc:
                if 'Expected normal weak respawn' not in str(exc):raise
                rejected.append(dict(seed=actual,reason=str(exc)));continue
            r=sentry(self.frame,side);p=canonical_xy(r['x'],r['y'],side)
            state_ok=(40.<=r['hp']<=160. and r['alive']) if injury else (r['hp']==40. and r['weak'])
            if contains(p,self.supply) or not state_ok:
                reason='inside_supply_after_preparation' if contains(p,self.supply) else 'injury_state_outside_band' if injury else 'normal_respawn_state_mismatch'
                rejected.append(dict(seed=actual,reason=reason,xy=p,hp=r['hp']));continue
            break
        else:raise RuntimeError('Cannot prepare '+('settled injury' if injury else 'normal weak respawn')+' outside supply: '+repr(rejected))
        self.actual_initial_xy=list(p);self.initial_course_distance=float(distance(p,self.supply))
        self.preparation.update(requested_seed=seed,rejected_layouts=rejected,course=self.course,initial_distance_m=self.initial_course_distance)
        return self.prepare_goal(row,'recovery')


class ChaseEnv(GoalMixin,NativeChase):
    def __init__(self,c,course='retreat'):
        self.course=course;super().__init__(c);self.sampling_planner=Planner(self.guard)
        self.guard.pair=self.pair

    def pair(self,rng):
        for _ in range(6000):
            p=rng.uniform([.7,.7],[27.3,14.3]);a=rng.uniform(-math.pi,math.pi)
            q=p+rng.uniform(7.2,10.5)*np.array([math.cos(a),math.sin(a)])
            if self.sampling_planner.safe.valid(p) and self.sampling_planner.safe.valid(q) and self.sampling_planner.route(p,q) is not None:return p,q
        raise RuntimeError('No broad chase pair')

    def reset(self,seed,side,phase=None):
        self.task=None;row=super().reset(seed,side)
        r=sentry(self.frame,side);p=canonical_xy(r['x'],r['y'],side)
        self.actual_initial_xy=list(p);self.initial_course_distance=0.
        self.route_index=0;self.target_goal=None
        return self.prepare_goal(row,'chase')

    def observation(self):
        # Controlled loss/reacquisition of the existing received position stream.
        if self.course=='reacquire' and hasattr(self,'start') and 8.<=self.frame['time']-self.start<12.:
            from rm_rl.waypoint.protocol27 import FIELD_INDEX
            self.features=self.features.copy()
            for k in ('x','y'):
                i=3*FIELD_INDEX['enemy.7.'+k];self.features[i+1]=0.
        return super().observation()

    def raw_commands(self):
        ownobs=self.match.observation(self.side,[7]);foeobs=self.match.observation(self.other,[7])
        self.executor.goal=self.goal if localization(self.features) is not None else None
        ours,self.states[0]=self.executor.act(ownobs,self.states[0]);ours['7'].pop('revive',None)
        target=sentry(self.frame,self.other);xy=np.asarray(canonical_xy(target['x'],target['y'],self.side))
        if self.target_goal is None or math.dist(xy,self.target_goal)<.6 or self.frame['time']>=getattr(self,'next_route',0.):
            # Continuous sampled route; the opponent may retreat into either half.
            own=sentry(self.frame,self.side);ego=np.asarray(canonical_xy(own['x'],own['y'],self.side));away=xy-ego
            for _ in range(60):
                turn=(math.pi/2 if self.route_index%2 else -math.pi/2) if self.course=='turn' else 0.
                direction=math.atan2(away[1],away[0])+turn+self.rng.uniform(-.7,.7)
                q=xy+self.rng.uniform(2.,5.)*np.array([math.cos(direction),math.sin(direction)])
                if self.planner.safe.valid(q) and self.planner.route(xy,q) is not None:self.target_goal=q;break
            if self.target_goal is None:self.target_goal=xy
            self.next_route=self.frame['time']+6.;self.route_index+=1
        module=self.executor.module;ctx=module.Context(foeobs,self.foe_memory)
        fields=module.drive(target,canonical_xy(*self.target_goal,self.side),foeobs,self.foe_memory,.25)
        fields.update(module.weapon(target,ctx,reach=7.,structures=False,drones_too=False))
        if self.rng.random()>.12:fields['fire']=False
        return {self.side:{'7':ours['7']},self.other:{'7':module.action(**fields)}}


def make_env(c,kind,course):
    return RecoveryEnv(c,course) if kind=='recovery' else ChaseEnv(c,course)
