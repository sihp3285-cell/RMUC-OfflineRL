"""Coordinate-level environment. Simulator truth stays in sensor/reward/critic code."""
import copy
import math
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from rm_rl.waypoint import protocol27 as protocol
from rm_rl.waypoint.teachers import StrategyRunner
from rm_rl.waypoint.executor import install_goal_resolver
from .control import CommandState, MapGuard, apply_goal


def sentry(frame,side):
    return next(r for r in frame['robots'] if r['team']==side and int(r['slot'])==7)


def privileged(frame,side):
    other='blue' if side=='red' else 'red'
    result=[frame['remaining']/420]
    for team in (side,other):
        for slot in (1,3,4,7):
            r=next(r for r in frame['robots'] if r['team']==team and int(r['slot'])==slot)
            x,y=canonical_xy(r['x'],r['y'],side)
            result.extend([x/28,y/15,r['hp']/max(1,r['max_hp']),float(r['alive']),r['ammo']/700])
        p=frame['positions'][team+'_outpost']
        result.extend([frame['bases'][team]['hp']/10000,frame['outposts'][team]['hp']/1500,
                       frame['teams'][team]['control']/1000,
                       float(p['controller']==side),float(p['controller']==other),float(p['control']=='full')])
    return np.asarray(result,np.float32)


class Executor:
    def __init__(self,path,sdk,side):
        self.module=StrategyRunner(path,sdk).module
        self.side,self.goal=side,None
        self.errors=[]
        original=self.module.decide
        def decide(*args,**kwargs):
            try:return original(*args,**kwargs)
            except Exception as exc:self.errors.append(repr(exc));raise
        self.module.decide=decide
        # None means hold locally, never the baseline's native strategic goal.
        install_goal_resolver(self.module,lambda r,ctx,old: canonical_xy(*map(float,self.goal),side) if self.goal is not None else (r['x'],r['y']))

    def act(self,obs,state):
        result=self.module.act(obs,state)
        if self.errors:raise RuntimeError(self.errors[-1])
        return result


def reward_terms(before,after,side,deaths_before,deaths_after,invalid,dt):
    other='blue' if side=='red' else 'red'
    a,b=sentry(before,side),sentry(after,side)
    # Bounded cumulative-damage potential reduces incentives to farm healing.
    damage=2*(math.tanh(b['damage']/6000)-math.tanh(a['damage']/6000))
    def team_damage(f):return f['teams'][side]['attack_damage']-f['teams'][other]['attack_damage']
    team=.5*(math.tanh(team_damage(after)/20000)-math.tanh(team_damage(before)/20000))
    p=before['positions'][side+'_outpost']
    control=(float(p['controller']==side)-float(p['controller']==other))*dt/420*1.5
    q=before['positions'][other+'_outpost']
    attack_control=float(q['controller']==side)*dt/420*.5
    # Mild bounded death cost: sacrificing a robot is not forbidden.
    death=-.15*(min(deaths_after,12)-min(deaths_before,12))
    terminal=0.
    if after['status']=='finished':
        terminal=0. if after.get('winner') is None else 5. if after['winner']==side else -5.
    return dict(damage=damage,team_damage=team,own_control=control,enemy_control=attack_control,
                death=death,invalid_coordinate=-float(invalid)*dt*.0005,terminal=terminal)


class CoordinateEnv:
    def __init__(self,config,worker=0):
        self.c=copy.deepcopy(config);self.worker=worker;self.match=None
        sys.path.insert(0,self.c['app'])
        from rmuc_arena.engine import arena_map
        self.guard=MapGuard(arena_map('rmuc2027'))
        self.sdk=str(Path(self.c['app'])/'rmuc_arena')

    def reset(self,seed,side,opponent):
        from rmuc_arena.engine import Match
        from rmuc_arena.models import mirrored_lineups
        self.side=side;self.other='blue' if side=='red' else 'red'
        self.seed,self.opponent=seed,opponent
        options=dict(seed=seed,duration=self.c['duration'],map_name='rmuc2027',lineups=mirrored_lineups(self.c['lineup'],'2027'))
        if self.match is None:self.match=Match(**options)
        else:self.match.reset(**options)
        self.sensor=ProtocolAdapter(RadarConfig(**self.c['sensor']),side,seed+193)
        self.command=CommandState(self.c['hysteresis'])
        self.executor=Executor(self.c['baseline'],self.sdk,side)
        self.base=StrategyRunner(self.c['baseline'],self.sdk)
        self.enemy=StrategyRunner(self.c['opponents'][opponent],self.sdk)
        self.es=self.bs=self.os=None
        self.stats=Counter();self.terms=Counter();self.visited=set();self.command_cells=set()
        self.stats['min_hp_fraction']=1.
        self.last_effective=None;self.wall=time.monotonic()
        self.frame=self.match.snapshot()
        self.features=self.sensor.observe(self.frame)
        return self.observe()

    def observe(self):
        return dict(obs=self.command.vector(self.features,float(self.frame['time'])),
                    privileged=privileged(self.frame,self.side))

    def step(self,goal,trace=False):
        start=self.frame
        now=float(start['time'])
        self.executor.goal=apply_goal(self.command,self.features,goal,now,self.guard)
        effective=self.executor.goal
        if effective is not None and self.last_effective is not None:
            change=float(np.linalg.norm(effective-self.last_effective))
            self.stats['goal_switches']+=change>.5
            self.stats['goal_shift_m']+=change
        self.last_effective=None if effective is None else effective.copy()
        self.stats['decisions']+=1
        self.stats['invalid_decisions']+=self.command.rejected
        total_reward=0.
        for _ in range(self.c['decision_ticks']//2):
            before=self.frame;a=sentry(before,self.side);t=before['time']
            acts,self.es=self.executor.act(self.match.observation(self.side,[7]),self.es)
            allies,self.bs=self.base.act(self.match.observation(self.side,[1,3,4,6]),self.bs)
            foes,self.os=self.enemy.act(self.match.observation(self.other,[1,3,4,6,7]),self.os)
            own={str(k):v for k,v in allies.items() if str(k) in ('1','3','4','6')}
            own.update({str(k):v for k,v in acts.items() if str(k)=='7'})
            cmd={self.side:own,self.other:foes}
            for _ in range(2):
                self.match.step(cmd)
                if self.match.status=='finished':break
            self.frame=self.match.snapshot();b=sentry(self.frame,self.side)
            dt=self.frame['time']-t
            old_deaths=self.stats['deaths'];self.stats['deaths']+=bool(a['alive'] and not b['alive'])
            terms=reward_terms(before,self.frame,self.side,old_deaths,self.stats['deaths'],self.command.rejected,dt)
            self.terms.update(terms);total_reward+=sum(terms.values())
            self.stats['duration_s']+=dt
            p=before['positions'][self.side+'_outpost']
            self.stats['enemy_control_s']+=dt*(p['controller']==self.other)
            self.stats['own_full_s']+=dt*(p['controller']==self.side and p['control']=='full')
            if a['alive']:
                self.stats['alive_s']+=dt
                self.stats['min_hp_fraction']=min(self.stats['min_hp_fraction'],a['hp']/max(a['max_hp'],1))
                xy=np.array(canonical_xy(a['x'],a['y'],self.side))
                self.visited.add(tuple(np.floor(xy).astype(int)))
                self.stats['path_length_m']+=math.hypot(a['x']-b['x'],a['y']-b['y']) if b['alive'] else 0.
                if effective is not None:
                    self.stats['command_alive_s']+=dt
                    self.command_cells.add(tuple(np.floor(effective).astype(int)))
                    old_points=((10.8,7.5),(11.13,10.64),(11.71,12.08),(1.4,13),(17.2,7.5))
                    self.stats['outside_old_points_s']+=dt*(min(math.dist(effective,p) for p in old_points)>1.)
                    self.stats['near_goal_s']+=dt*(math.dist(xy,effective)<=.8)
                    speed=math.hypot(a['x']-b['x'],a['y']-b['y'])/dt if b['alive'] else 0.
                    self.stats['stationary_away_s']+=dt*(speed<.1 and math.dist(xy,effective)>1.)
                    moving_foes=[r for r in before['robots'] if r['team']==self.other and r['alive'] and r.get('role')!='aerial'
                                 and math.hypot(r.get('vx',0),r.get('vy',0))>.2 and math.hypot(a['x']-r['x'],a['y']-r['y'])<=10]
                    if speed>.2 and moving_foes:
                        self.stats['moving_engagement_opportunity_s']+=dt
                        self.stats['moving_engagement_damage']+=max(0,b['damage']-a['damage'])
                else:self.stats['missing_command_alive_s']+=dt
            self.features=self.sensor.observe(self.frame)
            if self.match.status=='finished':break
        done=self.match.status=='finished'
        result={**self.observe(),'reward':float(total_reward),'done':done}
        if trace:
            r=sentry(self.frame,self.side)
            result['trace']=dict(time=self.frame['time'],raw_goal=np.asarray(goal).tolist(),
                effective_goal=None if effective is None else effective.tolist(),
                position=list(canonical_xy(r['x'],r['y'],self.side)),hp=r['hp'],alive=r['alive'],damage=r['damage'],
                rejected=bool(self.command.rejected),reward=total_reward,
                enemies=[dict(slot=e['slot'],position=list(canonical_xy(e['x'],e['y'],self.side)),alive=e['alive'])
                         for e in self.frame['robots'] if e['team']==self.other and e.get('role')!='aerial'])
        if done:result['episode']=self.summary()
        return result

    def summary(self):
        r=sentry(self.frame,self.side);s=dict(self.stats)
        s.update(seed=self.seed,side=self.side,opponent=self.opponent,winner=self.frame.get('winner'),
                 win=float(self.frame.get('winner')==self.side),damage_dealt=r['damage'],
                 reward_terms=dict(self.terms),return_total=sum(self.terms.values()),
                 visited_metre_cells=len(self.visited),command_metre_cells=len(self.command_cells),
                 wall_s=time.monotonic()-self.wall,engine_hash=self.frame['engine_hash'],rules_hash=self.frame['rules_hash'])
        for key,numerator,denominator in [('enemy_control_fraction','enemy_control_s','duration_s'),
            ('own_full_fraction','own_full_s','duration_s'),('outside_old_points_fraction','outside_old_points_s','command_alive_s'),
            ('near_goal_fraction','near_goal_s','command_alive_s'),('invalid_fraction','invalid_decisions','decisions')]:
            s[key]=self.stats[numerator]/max(1e-9,self.stats[denominator])
        return s

    def close(self):
        if self.match is not None:self.match.close()
