"""Randomized spatial exercises in the real Arena physics, not full matches.

The policy never receives a target ID, stage flag, oracle coordinate, or truth
position. Only the active exercise opponent is detected by the simulated radar.
Other robots remain idle. Curriculum rewards teach a spatial skill first; these
scores must not be presented as full-match tactical performance.
"""
from collections import Counter
import math
from pathlib import Path
import sys
import time
import numpy as np
from rm_rl.continuous.control import CommandState,apply_goal
from rm_rl.continuous.env import privileged,sentry
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint import protocol27 as protocol
from rm_rl.waypoint.radar import RadarConfig,canonical_xy
from rm_rl.waypoint.teachers import StrategyRunner
from .geometry import Geometry
from .boundary import Boundary, localization
from .local_search import search_when_unobserved


class Env:
    def __init__(self,c):
        self.c=c;self.match=None
        sys.path.insert(0,c['app']);sys.path.insert(0,str(Path(c['app'])/'rmuc_arena'))
        from rmuc_arena.engine import arena_map
        self.geometry=Geometry(arena_map('rmuc2027'))
        # Load navigation/aiming helpers only; never call act/decide/sentry.
        self.low=StrategyRunner(c['executor'],str(Path(c['app'])/'rmuc_arena')).module

    def reset(self,seed,side,stage):
        from rmuc_arena.engine import Match
        from rmuc_arena.models import mirrored_lineups
        self.seed,self.side,self.stage=seed,side,stage
        self.other='blue' if side=='red' else 'red';self.rng=np.random.default_rng(seed)
        self.target_slot=int(self.rng.choice(self.c.get("target_slots",[3,4])))
        start,target=self.geometry.pair(self.rng)
        physical_start=canonical_xy(*map(float,start),side)
        physical_target=canonical_xy(*map(float,target),side)
        robots={f'{team}-{slot}':{'ammo':0} for team in ('red','blue') for slot in (1,3,4,6,7)}
        heading=math.atan2(physical_target[1]-physical_start[1],physical_target[0]-physical_start[0])
        robots[f'{side}-7']=dict(x=physical_start[0],y=physical_start[1],heading=heading,aim=heading,ammo=500)
        robots[f'{self.other}-{self.target_slot}']=dict(x=physical_target[0],y=physical_target[1],heading=heading,aim=heading,ammo=150 if stage=='combat' else 0)
        options=dict(seed=seed,duration=420,map_name='rmuc2027',lineups=mirrored_lineups(cast_lineup(self.c),'2027'),training_scenario={'robots':robots})
        if self.match is None:self.match=Match(**options)
        else:self.match.reset(**options)
        self.frame=self.match.snapshot()
        self.sensor=ProtocolAdapter(RadarConfig(**self.c['sensor']),side,seed+291)
        self.command=(Boundary(self.c['hysteresis'],self.c['boundary']) if self.c.get('boundary')
                      else CommandState(self.c['hysteresis']))
        self.memory={};self.foe_memory={}
        self.features=self.observe_protocol()
        self.stats=Counter();self.terms=Counter();self.path=[];self.held_band=0.
        self.initial_distance=float(np.linalg.norm(start-target));self.stats['minimum_distance']=self.initial_distance
        self.wall=time.monotonic();self.next_retarget=0.;self.target_goal=target
        self.goal=None;self.initial_positions=(start.tolist(),target.tolist())
        self.last_hit_s=-math.inf
        self.startup_wait_s=0.
        if self.c.get('startup_wait_s',0)>0:
            # Advance real idle physics and the delayed packet queue. No truth
            # is inserted into missing localization and no actor is queried.
            while localization(self.features) is None and self.frame['time']<self.c['startup_wait_s']:
                self.match.step({});self.frame=self.match.snapshot()
                self.features=self.observe_protocol()
            self.startup_wait_s=float(self.frame['time'])
            if localization(self.features) is None:
                raise TimeoutError(f'No received localization after startup: {seed}/{side}')
        self.exercise_start_s=float(self.frame['time'])
        return self.observation()

    def target(self,frame):
        return next(r for r in frame['robots'] if r['team']==self.other and int(r['slot'])==self.target_slot)

    def observe_protocol(self):
        f=self.sensor.observe(self.frame).copy()
        for name,index in protocol.FIELD_INDEX.items():
            if name.startswith('enemy.'):
                parts=name.split('.')
                if len(parts)>2 and parts[1].isdigit() and int(parts[1])!=self.target_slot:
                    # Unavailable field is zero/invalid/old, not a synthetic dead robot.
                    f[3*index:3*index+3]=[0.,0.,1.]
        return f

    def observation(self):
        return dict(obs=self.command.vector(self.features,float(self.frame['time'])),privileged=privileged(self.frame,self.side))

    def commands(self):
        own=sentry(self.frame,self.side);target=self.target(self.frame);t=float(self.frame['time'])
        obs=self.match.observation(self.side,[7])
        # Low-level targeting is restricted to the exercise opponent. Structures
        # and idle robots cannot provide an alternative damage-farming reward.
        obs['robots']=[r for r in obs['robots'] if r['team']==self.side or (r['team']==self.other and int(r['slot'])==self.target_slot)]
        if self.c.get('filter_inactive_targets'):
            obs['enemies']=[r for r in obs['enemies'] if int(r['slot'])==self.target_slot]
        ctx=self.low.Context(obs,self.memory)
        goal=(own['x'],own['y']) if self.goal is None else canonical_xy(*map(float,self.goal),self.side)
        fields=self.low.drive(own,goal,obs,ctx.memory,.3)
        fields['posture']='move' if math.hypot(own['x']-goal[0],own['y']-goal[1])>.6 else 'attack'
        if self.stage=='combat':
            shot=self.low.weapon(own,ctx,reach=self.c.get('weapon_reach_m',10),structures=False,drones_too=False)
            shot,searching=search_when_unobserved(own,obs['enemies'],shot,self.c.get('local_search_rad_s',0))
            fields.update(shot)
            # Evaluator/executor diagnostics only: never appended to actor input.
            self.stats['local_control_cycles']+=1
            self.stats['target_locally_visible_cycles']+=any(int(r['slot'])==self.target_slot for r in obs['enemies'])
            self.stats['fire_request_cycles']+=bool(fields.get('fire'))
            self.stats['local_search_cycles']+=searching
        else:fields['fire']=False
        mine=self.low.action(**fields)
        foe_fields={'move':(0.,0.),'fire':False}
        if self.stage!='approach' and target['alive']:
            xy=np.array(canonical_xy(target['x'],target['y'],self.side))
            ego=np.array(canonical_xy(own['x'],own['y'],self.side))
            if t>=self.next_retarget or math.dist(xy,self.target_goal)<.5:
                self.target_goal=self.geometry.next_target(xy,ego,self.rng)
                self.next_retarget=t+float(self.rng.uniform(4.,8.))
            physical=canonical_xy(*map(float,self.target_goal),self.side)
            foe_obs=self.match.observation(self.other,[self.target_slot])
            foe_fields.update(self.low.drive(target,physical,foe_obs,self.foe_memory,.4))
            if self.stage=='combat':
                enemy_obs=self.match.observation(self.other,[self.target_slot])
                enemy_obs['robots']=[r for r in enemy_obs['robots'] if r['team']==self.other or int(r['slot'])==7]
                if self.c.get('filter_inactive_targets'):
                    enemy_obs['enemies']=[r for r in enemy_obs['enemies'] if int(r['slot'])==7]
                enemy_ctx=self.low.Context(enemy_obs,self.foe_memory)
                shot=self.low.weapon(target,enemy_ctx,reach=self.c.get('weapon_reach_m',10),structures=False,drones_too=False)
                shot,_=search_when_unobserved(target,enemy_obs['enemies'],shot,self.c.get('local_search_rad_s',0))
                # Intermittent return fire introduces risk after spatial tracking.
                if shot:shot['fire']=bool(shot.get('fire') and self.rng.random()<.15)
                foe_fields.update(shot)
        return {self.side:{'7':mine},self.other:{str(self.target_slot):self.low.action(**foe_fields)}}

    def step(self,goal,trace=False):
        initial=self.frame
        active=localization(self.features) is not None
        boundary=isinstance(self.command,Boundary)
        self.goal=(self.command.apply(self.features,goal,float(initial['time']),self.geometry) if boundary
                   else apply_goal(self.command,self.features,goal,float(initial['time']),self.geometry))
        self.stats['decisions']+=1;self.stats['invalid_decisions']+=self.command.rejected
        self.stats['active_decisions']+=active
        self.stats['missing_position_decisions']+=not active
        self.stats['no_goal_decisions']+=self.goal is None
        if boundary:
            info=self.command.last
            self.stats['raw_invalid_decisions']+=info['raw_invalid']
            self.stats['projected_decisions']+=info['projected']
            self.stats['projection_distance_m']+=info['correction_m']
            self.stats['reason.'+info['reason']]+=1
            self.stats['effective_invalid_decisions']+=self.goal is not None and not self.geometry.valid(self.goal)
        reward=-.02*float(self.command.rejected)
        if boundary and active:
            reward-=.02*self.command.last['raw_invalid']+.01*self.command.last['correction_m']
        self.terms['invalid']+=reward
        terminated=False;truncated=False
        for _ in range(self.c['decision_ticks']//2):
            before=self.frame;own=sentry(before,self.side);target=self.target(before)
            distance=math.hypot(own['x']-target['x'],own['y']-target['y'])
            cmd=self.commands()
            for _ in range(2):
                self.match.step(cmd)
                if self.match.status=='finished':break
            self.frame=self.match.snapshot();after=sentry(self.frame,self.side);after_target=self.target(self.frame)
            dt=self.frame['time']-before['time']
            next_distance=math.hypot(after['x']-after_target['x'],after['y']-after_target['y'])
            self.stats['duration_s']+=dt
            band=2.<=next_distance<=4.5
            self.held_band=self.held_band+dt if band else 0.
            self.stats['band_s']+=dt*band
            self.stats['minimum_distance']=min(self.stats['minimum_distance'],next_distance)
            self.stats['path_length_m']+=math.hypot(after['x']-own['x'],after['y']-own['y'])
            self.stats['target_path_m']+=math.hypot(after_target['x']-target['x'],after_target['y']-target['y'])
            dealt=min(max(0.,after['damage']-own['damage']),max(0.,target['hp']-after_target['hp']))
            if dealt>0:self.last_hit_s=float(self.frame['time'])
            self.stats['target_damage']+=dealt
            self.stats['damage_taken']+=max(0.,own['hp']-after['hp'])
            # Exercise objective is outcome-based. No policy target-coordinate
            # label and no reward for issuing a goal near the opponent.
            productive_range=(self.stage!='combat' or not self.c.get('combat_range_requires_hit')
                              or self.frame['time']-self.last_hit_s<=3.)
            terms=dict(progress=.20*(max(0.,distance-4.)-max(0.,next_distance-4.)),
                       maintain_range=.03*dt*band*productive_range,too_close=-.04*dt*(next_distance<1.2),
                       damage=2*dealt/max(1,target['max_hp']),
                       survival=-.4*max(0.,own['hp']-after['hp'])/max(1,own['max_hp']),time=-.002*dt)
            success=(self.stage=='approach' and self.held_band>=3.) or (self.stage=='combat' and not after_target['alive'] and self.stats['target_damage']>0)
            terminated=success or not after['alive'] or not after_target['alive'] or self.match.status=='finished'
            if terminated:
                terms['terminal']=1. if success else -.5
                self.stats['success']=float(success)
            self.terms.update(terms);reward+=sum(terms.values())
            self.features=self.observe_protocol()
            truncated=not terminated and self.frame['time']-self.exercise_start_s>=self.c['horizon_s']-1e-8
            if terminated or truncated:break
        out={**self.observation(), 'reward':float(reward),'done':terminated or truncated,
             'terminated':terminated,'truncated':truncated,'decision_active':active}
        if trace:
            r=sentry(self.frame,self.side);e=self.target(self.frame)
            out['trace']=dict(time=self.frame['time'],raw_goal=np.asarray(goal).tolist(),
                goal=None if self.goal is None else self.goal.tolist(),position=list(canonical_xy(r['x'],r['y'],self.side)),
                target=list(canonical_xy(e['x'],e['y'],self.side)),hp=r['hp'],target_hp=e['hp'],reward=reward,
                rejected=bool(self.command.rejected),stage=self.stage,
                boundary=self.command.last.copy() if boundary else None,
                received_localization=active)
        if out['done']:out['episode']=self.summary()
        return out

    def summary(self):
        a=sentry(self.frame,self.side);b=self.target(self.frame)
        result=dict(self.stats)
        result.update(seed=self.seed,side=self.side,stage=self.stage,target_slot=self.target_slot,
            initial_positions=self.initial_positions,initial_distance=self.initial_distance,
            final_distance=math.hypot(a['x']-b['x'],a['y']-b['y']),
            success=self.stats['success'],band_fraction=self.stats['band_s']/max(self.stats['duration_s'],1e-9),
            invalid_fraction=self.stats['invalid_decisions']/max(self.stats['active_decisions'] if self.c.get('boundary') else self.stats['decisions'],1),
            raw_invalid_fraction=self.stats['raw_invalid_decisions']/max(self.stats['active_decisions'],1) if self.c.get('boundary') else self.stats['invalid_decisions']/max(self.stats['decisions'],1),
            projected_fraction=self.stats['projected_decisions']/max(self.stats['active_decisions'],1),
            effective_invalid_fraction=self.stats['effective_invalid_decisions']/max(self.stats['active_decisions'],1),
            startup_wait_s=self.startup_wait_s,
            return_total=sum(self.terms.values()),reward_terms=dict(self.terms),wall_s=time.monotonic()-self.wall,
            engine_hash=self.frame['engine_hash'],rules_hash=self.frame['rules_hash'])
        result['distance_reduction']=result['initial_distance']-result['final_distance']
        return result

    def close(self):
        if self.match:self.match.close()


def cast_lineup(c):return {str(k):int(v) for k,v in c['lineup'].items()}
