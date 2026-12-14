"""Common full/native execution for frozen baselines and skill specialists."""
from collections import Counter
from pathlib import Path
import math

from . import runtime
from .boundary import Boundary
from .weapons import install, certify
from rm_rl.continuous_tasks.env import Env as Base
from rm_rl.continuous.env import Executor, sentry
from rm_rl.continuous_scratch.geometry import Geometry
from rm_rl.continuous_tasks.common import patch_search
from rm_rl.waypoint.research_run import CheckedRunner
from rm_rl.waypoint.protocol27 import value
from rm_rl.continuous_scratch.boundary import localization


class Env(Base):
    def __init__(self, c):
        runtime.setup(c)
        from rmuc_arena.engine import arena_map
        self.c=c; self.match=None; self.guard=Geometry(arena_map('rmuc2027'))

    def fresh_strategies(self):
        runtime.reset_caches(); sdk=str(Path(self.c['app'])/'rmuc_arena')
        self.executors={side:Executor(self.c['baseline'],sdk,side) for side in ('red','blue')}
        for side, executor in self.executors.items():
            patch_search(executor.module,self.c['local_search_rad_s'])
            original=executor.module.drive
            def drive(robot,goal,obs,memory,tolerance=.35,_original=original,_side=side):
                if robot['team']==_side and int(robot['slot'])==7:tolerance=min(tolerance,.08)
                return _original(robot,goal,obs,memory,tolerance)
            executor.module.drive=drive; install(executor.module)
        self.runners={p:CheckedRunner(p,sdk) for p in sorted(set([self.c['baseline'],*self.c['opponents'].values()]))}
        for runner in self.runners.values():install(runner.module)

    def reset(self, seed, side, phase='full', **kwargs):
        self.fresh_strategies(); self.native_stats=Counter(); self.native_events=[]; self.native_trace=[]
        self.keep_native_trace=False; self.last_native_state=None
        super().reset(seed,side,phase,**kwargs)
        if self.family=='chase':self.executor.module._specialist_target_slots=(7,)
        self.command=Boundary(self.c['hysteresis'],self.c['boundary'])
        return self.observation()

    def raw_commands(self):
        return super()._commands()

    def _commands(self):
        result=self.raw_commands()
        own=result[self.side]; foe=result[self.other]
        certify(self.executor.module,self.frame,{'7':own['7']},self.side)
        if self.family in ('chase','recovery_skill'):certify(self.executor.module,self.frame,foe,self.other)
        else:
            certify(self.ally.module,self.frame,{k:v for k,v in own.items() if str(k)!='7'},self.side)
            certify(self.enemy.module,self.frame,foe,self.other)
        r=sentry(self.frame,self.side); dt=.1; cmd=own['7']
        self.native_stats['weak_alive_s']+=dt*bool(r['alive'] and r['weak'])
        self.native_stats['weak_armed_s']+=dt*bool(r['alive'] and r['weak'] and r['ammo']>0)
        self.native_stats['empty_ammo_alive_s']+=dt*bool(r['alive'] and r['ammo']==0)
        self.native_stats['fire_requests']+=bool(cmd.get('fire'))
        if cmd.get('fire') and r['weak']:raise AssertionError('Weak sentry requested fire')
        state=(r['alive'],r['weak'])
        if state!=self.last_native_state:
            self.native_events.append(dict(time=self.frame['time'],alive=r['alive'],weak=r['weak'],hp=r['hp'],ammo=r['ammo'],damage=r['damage']))
            self.last_native_state=state
        if self.keep_native_trace:
            self.native_trace.append(dict(time=self.frame['time'],alive=r['alive'],weak=r['weak'],hp=r['hp'],ammo=r['ammo'],heat=r['heat'],
                damage=r['damage'],fire=bool(cmd.get('fire')),can_fire=bool(self.executor.module.can_fire(r)),
                selection=self.executor.module._specialist7_weapon_audit['recent'].get(r['id']),
                own_base_hp=self.frame['bases'][self.side]['hp'],enemy_base_hp=self.frame['bases'][self.other]['hp'],
                own_control=self.frame['teams'][self.side]['control'],enemy_control=self.frame['teams'][self.other]['control']))
        return result

    def step(self, goal, trace=False):
        active=localization(self.features) is not None and value(self.features,'ally.7.alive')!=0
        row=super().step(goal,trace=trace)
        row['action_active']=active
        row['decision_active']=localization(self.features) is not None and value(self.features,'ally.7.alive')!=0
        if trace:row['trace']['native_audit']=self.native_trace[-1] if self.native_trace else None
        return row

    def summary(self):
        result=super().summary(); total=Counter()
        modules=[self.executor.module,self.ally.module,self.enemy.module]
        for module in {id(m):m for m in modules}.values():
            counts=module._specialist7_weapon_audit['counts']
            for key,n in counts.items():
                if key.endswith('_max_m'):total[key]=max(total[key],n)
                else:total[key]+=n
        result.update(native_stats=dict(self.native_stats),life_weak_events=self.native_events,
                      all_ground_fire_audit=dict(total),all_ground_range_m=7.,all_ground_aircraft_attack=False)
        return result
