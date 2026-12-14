"""Native death/normal respawn/recovery exercises. No synthetic health edits."""
from collections import Counter
import math
import time
import numpy as np

from .env import Env
from .boundary import Boundary
from rm_rl.continuous.env import sentry, privileged
from rm_rl.continuous_tasks.common import Observations
from rm_rl.continuous_recovery.env import contains, distance, closest
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.waypoint.protocol27 import value


def interior_goal(point, zone, guard):
    vertices=np.asarray(zone['polygon']);center=vertices.mean(0);entry=closest(point,zone)
    candidates=[entry+.6*(center-entry)/max(.6,np.linalg.norm(center-entry)),center]
    lo,hi=vertices.min(0),vertices.max(0)
    for x in np.linspace(lo[0]+.2,hi[0]-.2,12):
        for y in np.linspace(lo[1]+.2,hi[1]-.2,12):candidates.append(np.array([x,y]))
    legal=[p for p in candidates if contains(p,zone) and guard.valid(p) and np.linalg.norm(closest(p,zone)-p)>.12]
    if not legal:raise RuntimeError('No reachable legal polygon interior candidate')
    return min(legal,key=lambda p:np.linalg.norm(p-point)).astype(np.float32)


class RecoveryEnv(Env):
    def __init__(self,c,stage='near'):
        super().__init__(c);self.stage=stage
        self.supply=next(z for z in self.guard.arena['zones'] if z['id']=='red_supply')
        self.home=[next(z for z in self.guard.arena['zones'] if z['id']=='red_'+k) for k in ('central','outpost')]

    def layout(self,seed):
        rng=np.random.default_rng(seed)
        for _ in range(6000):
            p=rng.uniform([3.85,10.3] if self.stage=='near' else [3.85,2.],
                          [6.8,14.3] if self.stage=='near' else [14.,14.2])
            if not self.guard.drill_valid(p) or self.guard.height(p)>.05:continue
            angle=rng.uniform(-math.pi,math.pi);q=p+3.3*np.array([math.cos(angle),math.sin(angle)])
            if self.guard.clear(p,q):return p,q
        raise RuntimeError('Cannot sample a physically injurable layout')

    def reset(self,seed,side,phase=None):
        from rmuc_arena.engine import Match
        from rmuc_arena.models import mirrored_lineups
        self.fresh_strategies();self.seed=seed;self.side=side;self.other='blue' if side=='red' else 'red'
        self.phase='recovery';self.family='recovery_skill';self.opponent='scripted7';self.teammate=self.c['baseline'];self.spec=None
        self.executor=self.executors[side];self.ally=self.runners[self.c['baseline']];self.enemy=self.ally
        self.rng=np.random.default_rng(seed+477);self.states=[None,None,None];self.foe_memory={}
        for attempt in range(12):
            p,q=self.layout(seed+attempt*3000009);a=canonical_xy(*p,side);b=canonical_xy(*q,side)
            angle=math.atan2(b[1]-a[1],b[0]-a[0])
            robots={f'{team}-{slot}':dict(ammo=0) for team in ('red','blue') for slot in (1,3,4,6,7)}
            robots[side+'-7']=dict(x=a[0],y=a[1],heading=angle,aim=angle,ammo=150)
            robots[self.other+'-7']=dict(x=b[0],y=b[1],heading=angle+math.pi,aim=angle+math.pi,ammo=500)
            # A separate native, unarmed target remains at the task area. Killing
            # the preparation shooter must not make rejoining impossible.
            tx,ty=canonical_xy(self.home[0]['x'],self.home[0]['y'],side)
            robots[self.other+'-3']=dict(x=tx,y=ty,ammo=0)
            options=dict(seed=seed,duration=420,map_name='rmuc2027',lineups=mirrored_lineups(self.c['lineup'],'2027'),training_scenario={'robots':robots})
            if self.match is None:self.match=Match(**options)
            else:self.match.reset(**options)
            self.frame=self.match.snapshot();memory={};dead=False;died_at=None
            for _ in range(800):
                own=sentry(self.frame,side)
                if not own['alive']:
                    if not dead:died_at=self.frame['time']
                    dead=True
                if dead and own['alive']:
                    if not own['weak'] or own['hp']>.11*own['max_hp']:raise AssertionError('Expected normal weak respawn')
                    break
                commands={}
                if not dead:
                    obs=self.match.observation(self.other,[7]);obs['enemies']=[e for e in obs['enemies'] if int(e['slot'])==7]
                    mod=self.executor.module;foe=sentry(self.frame,self.other)
                    shot=mod.weapon(foe,mod.Context(obs,memory),reach=7.,structures=False,drones_too=False)
                    commands={self.other:{'7':mod.action(move=(0.,0.),**shot)}}
                # No revive purchase is sent: physics produces an ordinary respawn.
                for _ in range(2):self.match.step(commands)
                self.frame=self.match.snapshot()
            else:continue
            if dead and own['alive']:break
        else:raise RuntimeError('Could not produce a real death and normal respawn')
        self.preparation=dict(attempts=attempt+1,death_time=died_at,respawn_time=self.frame['time'],hp=own['hp'],weak=own['weak'])
        self.sensor=ProtocolAdapter(RadarConfig(**self.c['sensor']),side,seed+193)
        self.features=self.sensor.observe(self.frame);startup=self.frame['time']
        while localization(self.features) is None and self.frame['time']-startup<3.:
            self.match.step({});self.frame=self.match.snapshot();self.features=self.sensor.observe(self.frame)
        if localization(self.features) is None:raise TimeoutError('Missing delayed self localization')
        self.start=float(self.frame['time']);self.wall=time.monotonic();self.initial_hp=sentry(self.frame,side)['hp'];self.initial_damage=sentry(self.frame,side)['damage']
        self.highest_hp=self.initial_hp;self.real_healing=0.;self.command=Boundary(self.c['hysteresis'],self.c['boundary']);self.goal=None;self.last_active=False
        self.native_stats=Counter();self.native_events=[];self.native_trace=[];self.last_native_state=None;self.keep_native_trace=False
        self.terms=Counter();self.stats=Counter();self.steps=0;self.entered=False;self.recovered=False;self.rejoined=False;self.recovered_at=None;self.recovery_damage=0.
        return self.observation()

    def raw_commands(self):
        obs=self.match.observation(self.side,[7]);self.executor.goal=self.goal if localization(self.features) is not None else None
        own,self.states[0]=self.executor.act(obs,self.states[0]);foe=sentry(self.frame,self.other);module=self.executor.module
        # This course explicitly studies normal respawn, not a paid full-HP
        # purchase that could satisfy the recovery metric without any healing.
        own['7'].pop('revive',None)
        fields=dict(move=(0.,0.),fire=False);elapsed=self.frame['time']-self.start
        if self.recovered or (self.stage=='pressure' and 4.<=elapsed<28.):
            fo=self.match.observation(self.other,[7]);fo['enemies']=[e for e in fo['enemies'] if int(e['slot'])==7]
            ctx=module.Context(fo,self.foe_memory)
            goal=self.home[0] if self.recovered else self.supply
            physical=canonical_xy(goal['x'],goal['y'],self.side)
            fields.update(module.drive(foe,physical,fo,self.foe_memory,.3))
            # Keep the declared intermittent pressure after recovery too; the
            # opponent must not silently jump to 100% fire permission mid-task.
            if self.rng.random()<.12:
                fields.update(module.weapon(foe,ctx,reach=7.,structures=False,drones_too=False))
        return {self.side:{'7':own['7']},self.other:{'7':module.action(**fields)}}

    def step(self,goal,trace=False):
        active=localization(self.features) is not None and value(self.features,'ally.7.alive')!=0
        self.goal=self.command.apply(self.features,goal,self.frame['time'],self.guard) if active else None
        boundary=dict(self.command.last);self.steps+=1;total=0.;terminal=False
        self.stats['raw_invalid']+=boundary.get('raw_invalid',False);self.stats['unresolved']+=boundary.get('unresolved',False)
        self.stats['effective_invalid']+=self.goal is not None and not self.guard.valid(self.goal)
        for _ in range(self.c['decision_ticks']//2):
            before=self.frame;a=sentry(before,self.side);axy=canonical_xy(a['x'],a['y'],self.side)
            commands=self._commands()
            for _ in range(2):
                self.match.step(commands)
                if self.match.status=='finished':break
            self.frame=self.match.snapshot();b=sentry(self.frame,self.side);bxy=canonical_xy(b['x'],b['y'],self.side);dt=self.frame['time']-before['time']
            oldd=distance(axy,self.supply) if not self.recovered else min(distance(axy,z) for z in self.home)
            newd=distance(bxy,self.supply) if not self.recovered else min(distance(bxy,z) for z in self.home)
            terms=dict(progress=.5*(oldd-newd),time=-.005*dt)
            inside=contains(bxy,self.supply);self.stats['supply_time_s']+=dt*bool(inside and b['alive'])
            if inside and b['alive']:
                if not self.entered:terms['entered_once']=1.;self.entered=True
                actual_gain=a['alive'] and b.get('instant_revives',0)==a.get('instant_revives',0) and b['hp']>a['hp']
                gain=max(0.,b['hp']-max(self.highest_hp,a['hp'])) if actual_gain else 0.
                terms['hp_gain']=4.*gain/max(1.,b['max_hp']-self.initial_hp);self.real_healing+=gain
                if actual_gain:self.highest_hp=max(self.highest_hp,b['hp'])
            if not self.recovered and inside and b['alive'] and b['hp']>=.8*b['max_hp'] and not b['weak'] and self.real_healing>=.8*b['max_hp']-self.initial_hp-.01:
                self.recovered=True;self.recovered_at=self.frame['time']-self.start;self.recovery_damage=b['damage'];terms['recovered_once']=5.
            if self.recovered and not self.rejoined and any(contains(bxy,z) for z in self.home) and b['alive'] and not b['weak'] and b['damage']>self.recovery_damage:
                self.rejoined=True;terms['rejoined_once']=3.
            self.stats['deaths']+=bool(a['alive'] and not b['alive']);self.stats['duration_s']+=dt
            if a['alive'] and not b['alive']:terms['death']=-5.
            terminal=(self.recovered if self.stage=='near' else self.rejoined) or self.stats['deaths']>=2 or self.match.status=='finished'
            self.features=self.sensor.observe(self.frame);self.terms.update(terms);total+=sum(terms.values())
            if terminal:break
        geometry=-.01*boundary.get('raw_invalid',0)-.02*boundary.get('unresolved',0)
        total+=geometry;self.terms['geometry']+=geometry
        truncated=not terminal and self.frame['time']-self.start>=(120 if self.stage=='near' else 180)
        row={**self.observation(), 'reward':total,'done':bool(terminal or truncated),'terminated':bool(terminal),'truncated':bool(truncated),'action_active':active}
        if trace:row['trace']=dict(time=self.frame['time']-self.start,hp=b['hp'],weak=b['weak'],ammo=b['ammo'],damage=b['damage'],position=list(bxy),goal=None if self.goal is None else self.goal.tolist(),boundary=boundary,recovered=self.recovered,rejoined=self.rejoined)
        if row['done']:row['episode']=self.summary()
        return row

    def summary(self):
        r=sentry(self.frame,self.side)
        result=dict(seed=self.seed,side=self.side,stage=self.stage,preparation=self.preparation,recovered=self.recovered,rejoined=self.rejoined,
                    recovered_at=self.recovered_at,entered_supply=self.entered,initial_hp=self.initial_hp,final_hp=r['hp'],final_weak=r['weak'],
                    real_hp_gain=self.real_healing,normal_respawn_only=True,
                    damage_after_recovery=r['damage']-self.recovery_damage if self.recovered else 0.,
                    **dict(self.stats),native_stats=dict(self.native_stats),life_weak_events=self.native_events,
                    reward_terms=dict(self.terms),return_total=sum(self.terms.values()),wall_s=time.monotonic()-self.wall)
        result.update(raw_invalid=self.stats['raw_invalid']/max(1,self.steps),unresolved=self.stats['unresolved']/max(1,self.steps),
                      effective_invalid=self.stats['effective_invalid']/max(1,self.steps))
        return result

    def positive_goal(self):
        xy=np.array([value(self.features,'ally.7.'+k) for k in ('x','y')],float)
        if not np.isfinite(xy).all():return np.zeros(2,np.float32)
        if not self.recovered:return interior_goal(xy,self.supply,self.guard)
        return min((interior_goal(xy,z,self.guard) for z in self.home),key=lambda p:np.linalg.norm(p-xy))
