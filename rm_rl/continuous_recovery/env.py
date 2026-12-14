"""Actual injury -> supply contact -> actual HP recovery -> combat rejoin.

Only the native protocol adapter constructs actor observations. Truth is used
for preparing/evaluating the exercise and rewards, never for actor decisions.
"""
from collections import Counter
import math
from pathlib import Path
import time
import numpy as np
from rm_rl.continuous.env import Executor, privileged, sentry
from rm_rl.continuous_scratch.boundary import Boundary, localization
from rm_rl.continuous_scratch.geometry import Geometry
from rm_rl.continuous_tasks.common import setup, patch_search
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from rm_rl.waypoint import protocol27 as protocol
from scripts.arena.range_gate import install
from .control import RecoveryLatch


def contains(point, z):
    from sdk import point_in_polygon
    return bool(point_in_polygon(*point,z['polygon'])) if z.get('polygon') else math.dist(point,(z['x'],z['y']))<=z['radius']


def closest(point, z):
    p=np.asarray(point,float);a=np.asarray(z['polygon'],float);b=np.roll(a,-1,axis=0);edge=b-a
    t=np.clip(((p-a)*edge).sum(1)/np.maximum((edge*edge).sum(1),1e-8),0,1)
    candidates=a+t[:,None]*edge
    return candidates[np.argmin(((candidates-p)**2).sum(1))]


def distance(point,z):
    return 0. if contains(point,z) else float(np.linalg.norm(closest(point,z)-point))


class Env:
    def __init__(self,c,stage):
        self.c,self.stage=c,stage;self.match=None;setup(c)
        from rmuc_arena.engine import arena_map
        self.arena=arena_map('rmuc2027');self.guard=Geometry(self.arena)
        self.supply=next(z for z in self.arena['zones'] if z['id']=='red_supply')
        self.home=[next(z for z in self.arena['zones'] if z['id']=='red_'+kind) for kind in ('central','outpost')]
        sdk=str(Path(c['app'])/'rmuc_arena')
        self.executors={s:Executor(c['baseline'],sdk,s) for s in ('red','blue')}
        self.audits={}
        for s,e in self.executors.items():
            patch_search(e.module,c['local_search_rad_s'])
            self.audits[s]=install(e.module,None,'capped7',allow_drones=False)

    def specification(self,seed):
        rng=np.random.default_rng(seed)
        for _ in range(5000):
            start=rng.uniform([3.85,10.3] if self.stage=='near' else [3.85,2.],
                              [6.8,14.3] if self.stage=='near' else [14.,14.3])
            if not self.guard.drill_valid(start) or self.guard.height(start)>.05:continue
            angle=rng.uniform(-math.pi,math.pi)
            foe=start+3.5*np.array([math.cos(angle),math.sin(angle)])
            if self.guard.clear(start,foe):
                return start,foe,float(rng.uniform(.24,.36))
        raise RuntimeError('Cannot sample an injurable recovery start')

    def reset(self,seed,side):
        from rmuc_arena.engine import Match
        from rmuc_arena.models import mirrored_lineups
        self.seed,self.side=seed,side;self.other='blue' if side=='red' else 'red'
        self.rng=np.random.default_rng(seed+477);self.executor=self.executors[side]
        self.audit=self.audits[side];self.audit.clear()
        self.memory={};self.foe_memory={};self.state=None
        for attempt in range(12):
            self.preparation_attempts=attempt+1
            start,foe,hp_target=self.specification(seed+attempt*3000009)
            self.initial_canonical=start.copy();self.foe_canonical=foe.copy()
            a=canonical_xy(*map(float,start),side);b=canonical_xy(*map(float,foe),side)
            angle=math.atan2(b[1]-a[1],b[0]-a[0])
            robots={f'{team}-{slot}':dict(ammo=0) for team in ('red','blue') for slot in (1,3,4,6,7)}
            robots[side+'-7']=dict(x=a[0],y=a[1],heading=angle,aim=angle,ammo=300)
            robots[self.other+'-7']=dict(x=b[0],y=b[1],heading=angle+math.pi,aim=angle+math.pi,ammo=300)
            options=dict(seed=seed,duration=420,map_name='rmuc2027',lineups=mirrored_lineups(self.c['lineup'],'2027'),
                         training_scenario={'robots':robots})
            if self.match is None:self.match=Match(**options)
            else:self.match.reset(**options)
            self.frame=self.match.snapshot()
            if self._injure(hp_target):break
        else:raise RuntimeError(f'Could not physically prepare recovery {seed}/{side}')
        self.preparation_s=float(self.frame['time']);self.start=self.preparation_s
        self.sensor=ProtocolAdapter(RadarConfig(**self.c['sensor']),side,seed+193)
        self.features=self.sensor.observe(self.frame)
        while localization(self.features) is None and self.frame['time']-self.start<3.:
            self.match.step({});self.frame=self.match.snapshot();self.features=self.sensor.observe(self.frame)
        if localization(self.features) is None:raise TimeoutError('Missing delayed self position')
        self.start=float(self.frame['time']);self.initial_hp=sentry(self.frame,side)['hp']
        self.command=Boundary(self.c['hysteresis'],self.c['boundary']);self.latch=RecoveryLatch(**self.c['recovery_latch'],return_polygons=[z['polygon'] for z in self.home])
        self.goal=None;self.last_active=False;self.stats=Counter();self.terms=Counter();self.entered=False
        self.recovered=False;self.recovered_at=None;self.rejoined=False;self.damage_after_recovery=0.
        self.highest_hp=self.initial_hp;self.steps=0;self.wall=time.monotonic();self.audit.clear();self.home_dwell=0.
        return self.observation()

    def _injure(self,target):
        memory={};module=self.executor.module
        for _ in range(250):
            a=sentry(self.frame,self.side)
            if not a['alive']:return False
            if a['hp']/a['max_hp']<=target:return True
            foe=sentry(self.frame,self.other);obs=self.match.observation(self.other,[7])
            obs['enemies']=[r for r in obs['enemies'] if int(r['slot'])==7]
            ctx=module.Context(obs,memory)
            fields=module.weapon(foe,ctx,reach=7.,structures=False,drones_too=False)
            action=module.action(move=(0.,0.),**fields)
            for _ in range(2):self.match.step({self.other:{'7':action}})
            self.frame=self.match.snapshot()
        return False

    def observation(self):
        active=localization(self.features) is not None and protocol.value(self.features,'ally.7.alive')!=0
        recovering=self.latch.update(self.features,float(self.frame['time']))
        reset=not active or not self.last_active;self.last_active=active
        return dict(obs=self.command.vector(self.features,float(self.frame['time'])),privileged=privileged(self.frame,self.side),
                    rnn_reset=reset,decision_active=bool(active and recovering),use_recovery=recovering,
                    time=float(self.frame['time']))

    def commands(self):
        obs=self.match.observation(self.side,[7]);obs['enemies']=[r for r in obs['enemies'] if int(r['slot'])==7]
        self.executor.goal=self.goal
        own,self.state=self.executor.act(obs,self.state)
        target=sentry(self.frame,self.other);module=self.executor.module
        foe_fields={'move':(0.,0.),'fire':False}
        t=self.frame['time']-self.start
        if self.stage=='pressure' and 4.<=t<28. and target['alive']:
            fo=self.match.observation(self.other,[7]);fo['enemies']=[r for r in fo['enemies'] if int(r['slot'])==7]
            ctx=module.Context(fo,self.foe_memory)
            # Scripted opponent heads towards the exercise's initial position.
            foe_fields.update(module.drive(target,canonical_xy(*map(float,self.initial_canonical),self.side),fo,self.foe_memory,.4))
            shot=module.weapon(target,ctx,reach=7.,structures=False,drones_too=False)
            if shot:shot['fire']=bool(shot.get('fire') and self.rng.random()<.12)
            foe_fields.update(shot)
        return {self.side:{'7':own['7']},self.other:{'7':module.action(**foe_fields)}}

    def step(self,proposed,trace=False):
        active=bool(localization(self.features) is not None and self.latch.active)
        self.goal=self.command.apply(self.features,proposed,self.frame['time'],self.guard)
        boundary=dict(self.command.last);self.steps+=1
        self.stats['raw_invalid']+=boundary['raw_invalid'];self.stats['unresolved']+=boundary['unresolved']
        self.stats['effective_invalid']+=self.goal is not None and not self.guard.valid(self.goal)
        total=0.;terminated=False
        for _ in range(self.c['decision_ticks']//2):
            before=self.frame;a=sentry(before,self.side);xy=canonical_xy(a['x'],a['y'],self.side)
            d=distance(xy,self.supply);commands=self.commands()
            for _ in range(2):
                self.match.step(commands)
                if self.match.status=='finished':break
            self.frame=self.match.snapshot();b=sentry(self.frame,self.side)
            new_xy=canonical_xy(b['x'],b['y'],self.side);dt=self.frame['time']-before['time']
            inside=contains(new_xy,self.supply);new_d=distance(new_xy,self.supply)
            home_before=min(distance(xy,z) for z in self.home);home_after=min(distance(new_xy,z) for z in self.home)
            terms=dict(time=-.003*dt,progress=.15*(d-new_d) if not self.recovered else 0.,
                       return_progress=.1*(home_before-home_after) if self.recovered else 0.)
            if inside and b['alive']:
                self.stats['supply_time_s']+=dt
                if not self.entered:terms['first_entry']=.25;self.entered=True
                gain=max(0.,b['hp']-max(self.highest_hp,a['hp']))
                terms['real_hp_gain']=3.*gain/max(1.,b['max_hp']-self.initial_hp)
                self.highest_hp=max(self.highest_hp,b['hp'])
            if inside and b['alive'] and b['hp']>=.8*b['max_hp'] and not self.recovered:
                self.recovered=True;self.recovered_at=self.frame['time']-self.start
                self.damage_after_recovery=b['damage'];terms['recovered_once']=2.
            self.home_dwell=self.home_dwell+dt if self.recovered and any(contains(new_xy,z) for z in self.home) else 0.
            if self.recovered and not inside and b['alive'] and (b['damage']>self.damage_after_recovery or self.home_dwell>=2.):
                self.rejoined=True;terms['rejoined_once']=1.5
            self.stats['path_length_m']+=math.dist(xy,new_xy) if b['alive'] else 0.
            self.stats['damage_taken']+=max(0.,a['hp']-b['hp'])
            self.stats['duration_s']+=dt
            success=self.recovered if self.stage=='near' else self.rejoined
            terminated=success or not b['alive'] or self.match.status=='finished'
            if not b['alive']:terms['death']=-5.
            self.terms.update(terms);total+=sum(terms.values())
            self.features=self.sensor.observe(self.frame)
            if terminated:break
        geometry=-.01*boundary['raw_invalid']-.02*boundary['unresolved']-.005*boundary['correction_m']
        total+=geometry;self.terms['geometry']+=geometry
        truncated=not terminated and self.frame['time']-self.start>=self.c['recovery_horizon_s']
        result={**self.observation(), 'reward':float(total),'done':terminated or truncated,
                'terminated':bool(terminated),'truncated':bool(truncated),'decision_active':active}
        if trace:
            r=sentry(self.frame,self.side)
            result['trace']=dict(time=self.frame['time']-self.start,position=list(canonical_xy(r['x'],r['y'],self.side)),
                hp=r['hp'],raw_goal=np.asarray(proposed).tolist(),goal=None if self.goal is None else self.goal.tolist(),
                recovering=self.latch.active,boundary=boundary,audit=dict(in_supply=contains(canonical_xy(r['x'],r['y'],self.side),self.supply),recovered=self.recovered,rejoined=self.rejoined))
        if result['done']:result['episode']=self.summary()
        return result

    def summary(self):
        r=sentry(self.frame,self.side);audit=dict(self.audit)
        if audit.get('fire_over_7m',0) or audit.get('fire_requests.drone',0):raise AssertionError('Attack contract violated')
        return dict(seed=self.seed,side=self.side,stage=self.stage,initial_hp=self.initial_hp,final_hp=r['hp'],
                    entered_supply=self.entered,recovered=self.recovered,rejoined=self.rejoined,own_dead=not r['alive'],
                    recovered_at=self.recovered_at,preparation_s=self.preparation_s,preparation_attempts=self.preparation_attempts,
                    **dict(self.stats),raw_invalid_fraction=self.stats['raw_invalid']/max(1,self.steps),
                    unresolved_fraction=self.stats['unresolved']/max(1,self.steps),
                    effective_invalid_fraction=self.stats['effective_invalid']/max(1,self.steps),
                    reward_terms=dict(self.terms),return_total=sum(self.terms.values()),fire_audit=audit,wall_s=time.monotonic()-self.wall)

    def close(self):
        if self.match is not None:self.match.close()
