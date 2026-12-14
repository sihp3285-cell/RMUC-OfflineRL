"""Learn defense only while frozen recovery/chase handle their own modes."""
import numpy as np
from .env import Env
from .policy import Controller
from .boundary import Boundary
from rm_rl.continuous.env import sentry
from rm_rl.continuous_tasks.objectives import Audit
from rm_rl.continuous_recovery.env import contains
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig,canonical_xy


class DefenseEnv(Env):
    def reset(self,seed,side,phase=None):
        self.controller=None;self.last_train_mode=None
        super().reset(seed,side,'skills',family='defense',horizon=180,
                      opponent=self.c['training_opponents'][seed%len(self.c['training_opponents'])],teammate=self.c['baseline'])
        self.spec['pressure']=False
        module=self.executor.module;memories={};home=next(z for z in self.guard.arena['zones'] if z['id']=='red_central')
        from rmuc_arena.models import mirrored_lineups
        robots={key:dict(v) for key,v in self.spec['robots'].items()}
        rng=np.random.default_rng(seed+911)
        for _ in range(1000):
            start=rng.uniform([4.5,6.5],[6.,8.5])
            if self.guard.valid(start):break
        else:raise RuntimeError('No legal defense start')
        x,y=canonical_xy(*start,side);robots[side+'-7'].update(x=x,y=y)
        for slot,point in ((3,(3.2,6.15)),(4,(3.2,8.85))):
            x,y=canonical_xy(*point,side);robots[side+'-'+str(slot)].update(x=x,y=y)
        x,y=canonical_xy(home['x'],home['y'],side);robots[self.other+'-7'].update(x=x,y=y)
        for slot,point in ((3,(24.8,8.85)),(4,(24.8,6.15))):
            x,y=canonical_xy(*point,side);robots[self.other+'-'+str(slot)].update(x=x,y=y)
        self.match.reset(seed=seed,duration=420,map_name='rmuc2027',lineups=mirrored_lineups(self.c['lineup'],'2027'),training_scenario={'robots':robots})
        self.frame=self.match.snapshot()
        # Produce actual loss of the own card before the exercise. Never edit a
        # control flag or base HP. Both sides move through normal physics.
        for _ in range(200):
            if self.frame['positions'][side+'_outpost']['controller']==self.other:break
            commands={self.other:{'7':module.action(move=(0.,0.),fire=False)}}
            for _ in range(2):self.match.step(commands)
            self.frame=self.match.snapshot()
        else:raise RuntimeError('Could not physically prepare opponent control')
        self.preparation_s=self.frame['time'];self.start=self.frame['time'];self.sensor=ProtocolAdapter(RadarConfig(**self.c['sensor']),side,seed+193)
        self.features=self.sensor.observe(self.frame)
        for _ in range(8):
            self.match.step({});self.frame=self.match.snapshot();self.features=self.sensor.observe(self.frame)
        self.start=self.frame['time'];self.command=Boundary(self.c['hysteresis'],self.c['boundary'])
        self.audit=Audit(self.frame,side,self.match.arena,self.start);self.states=[None,None,None];self.last_active=False
        self.controller=Controller(self.c,'defense_candidate',self.c['qualified_recovery'],self.c['chase'])
        self.hold_s=0.;self.defense_success=False
        return self.observation()

    def observation(self):
        row=super().observation()
        if getattr(self,'controller',None) is not None:
            row['controller_rnn_reset']=row['rnn_reset']
            mode=self.controller.choose(row['obs'],float(self.frame['time']))
            row['rnn_reset']=row['rnn_reset'] or mode!='defense' or mode!=self.last_train_mode
            self.last_train_mode=mode
        self.current_row=row
        return row

    def step(self,goal,trace=False):
        row=self.current_row;active=bool(row['decision_active'] and self.controller.mode=='defense')
        policy_row=dict(row,rnn_reset=row.get('controller_rnn_reset',row['rnn_reset']))
        chosen=self.controller.predict(self,policy_row,defense_goal=goal)
        result=super().step(chosen,trace=trace);result['action_active']=active
        r=sentry(self.frame,self.side);xy=canonical_xy(r['x'],r['y'],self.side)
        home=[z for z in self.guard.arena['zones'] if z['id'] in ('red_central','red_outpost')]
        controlled=self.frame['positions'][self.side+'_outpost']['controller']==self.side
        self.hold_s=self.hold_s+1. if controlled and r['alive'] and any(contains(xy,z) for z in home) else 0.
        if self.hold_s>=5.:
            self.defense_success=True;result.update(done=True,terminated=True,truncated=False,episode=self.summary())
        return result

    def summary(self):
        r=super().summary();r['defense_success']=getattr(self,'defense_success',False);return r
