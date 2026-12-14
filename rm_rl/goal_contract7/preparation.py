"""Nonlethal injury through native hits. No health/pose writes or revive purchases."""
from collections import Counter
import math
import time
import numpy as np
from rm_rl.specialist7.boundary import Boundary
from rm_rl.continuous.env import sentry
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig,canonical_xy
from rm_rl.continuous_scratch.boundary import localization


def injury_status(robot,target_hp,pending):
    """Preparation only: let every native projectile resolve before accepting HP."""
    if not robot['alive']:return 'reject'
    if pending:return 'wait'
    if robot['hp']<40.:return 'reject'
    return 'accept' if robot['hp']<=target_hp else 'fire'


def reset_injured(self,seed,side,phase=None):
    from rmuc_arena.engine import Match
    from rmuc_arena.models import mirrored_lineups
    self.fresh_strategies();self.seed=seed;self.side=side;self.other='blue' if side=='red' else 'red'
    self.phase='recovery';self.family='recovery_skill';self.opponent='scripted7';self.teammate=self.c['baseline'];self.spec=None
    self.executor=self.executors[side];self.ally=self.runners[self.c['baseline']];self.enemy=self.ally
    self.rng=np.random.default_rng(seed+477);self.states=[None,None,None];self.foe_memory={}
    rejected=[]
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
        self.frame=self.match.snapshot();memory={};fire_requests=0;status='wait'
        for _ in range(1600):
            own=sentry(self.frame,side)
            status=injury_status(own,self.injury_target_hp,len(self.frame['projectiles']))
            if status in ('accept','reject'):break
            commands={}
            if status=='fire':
                obs=self.match.observation(self.other,[7]);obs['enemies']=[e for e in obs['enemies'] if int(e['slot'])==7]
                mod=self.executor.module;foe=sentry(self.frame,self.other)
                shot=mod.weapon(foe,mod.Context(obs,memory),reach=7.,structures=False,drones_too=False)
                commands={self.other:{'7':mod.action(move=(0.,0.),**shot)}}
                fire_requests+=bool(shot.get('fire'))
            # One native tick, then wait for in-flight projectiles before firing
            # again. Waiting never edits HP, bullets, poses or firing physics.
            self.match.step(commands)
            self.frame=self.match.snapshot()
        if status=='accept':break
        rejected.append(dict(layout_seed=seed+attempt*3000009,hp=own['hp'],alive=own['alive'],
            pending_projectiles=len(self.frame['projectiles']),reason='timeout' if status not in ('reject','accept') else 'outside_injury_band'))
    else:raise RuntimeError('Could not produce settled nonlethal injury: '+repr(rejected))
    self.preparation=dict(attempts=attempt+1,injury_only=True,target_hp=self.injury_target_hp,hp=own['hp'],weak=own['weak'],
        pending_projectiles=0,fire_requests=fire_requests,rejected_preparations=rejected,projectile_settling=True)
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
