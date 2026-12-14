import numpy as np
import torch
from rm_rl.continuous_recovery.model import load as load_chase
from rm_rl.goal_contract7.model import load as load_recovery
from rm_rl.goal_contract7.task import Task
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.waypoint.protocol27 import value
from .resources import ResourceDemand
from .tasks import SupplyTask,ReturnTask
from .boundary import Boundary


class Controller:
    def __init__(self,c,return_enabled=False,route_enabled=False):
        self.c = c
        self.models = {'chase': load_chase(c['chase'])[0],
                       'recovery': load_recovery(c['candidate_recovery'])[0]}
        self.h = {name: torch.zeros(1, model.hidden) for name, model in self.models.items()}
        self.mode = 'chase'
        self.previous_mode = None
        self.switches = 0
        self.since = 0.
        self.demand=ResourceDemand(**c.get('resource_demand',{}));self.return_enabled=return_enabled;self.route_enabled=route_enabled
        self.task=None;self.bridge=None;self.previous_driver=None;self.action_source='initial';self.events=[]

    def predict(self,env,row,defense_goal=None):
        obs=row['obs'][:334];now=float(env.frame['time']);recovering=self.demand.update(obs,now)
        if not row['decision_active']:
            for h in self.h.values():h.zero_()
            self.previous_mode=None;self.bridge=None;self.action_source='inactive';return np.zeros(2,np.float32)
        danger=any((value(obs,'ally.outpost.enemy_control_'+k) or 0)>.5 for k in ('full','temporary'))
        if recovering:
            if self.bridge is not None:self.events.append(dict(time=now,kind='return_interrupted_by_resource_need'));self.bridge=None
            desired='recovery'
        else:
            if self.demand.completed and self.return_enabled and danger:
                self.bridge=ReturnTask(env.planner,now,obs)
                self.events.append(dict(time=now,kind='return_started',goal=None if self.bridge.fixed is None else self.bridge.fixed.tolist()))
            if self.bridge is not None:
                self.bridge.update(obs,now)
                if self.bridge.phase in ('failed','complete'):
                    self.events.append(dict(time=now,kind='return_'+self.bridge.phase,reason=self.bridge.failure));self.bridge=None
            desired='return' if self.bridge is not None else 'chase'
        entry=desired!=self.previous_mode or row['rnn_reset']
        if desired!=self.mode:self.mode=desired;self.switches+=1;self.since=now
        if entry:
            if desired in self.h:self.h[desired].zero_()
            self.task=SupplyTask(env.planner,now,self.demand) if desired=='recovery' else self.bridge if desired=='return' else Task('chase',env.planner,now,1e9,())
        self.previous_mode=desired
        self.task.update(obs,now)
        if not isinstance(env.command,Boundary):
            previous=env.command;env.command=Boundary(self.c,self.task,self.route_enabled)
            for name in ('filter','raw','rejected','previous_xy','previous_t'):setattr(env.command,name,getattr(previous,name))
        env.command.task=self.task
        if desired=='return':driver='return_goal_rule';goal=self.task.goal
        elif desired=='recovery' and self.demand.ready:driver='confirm_completion_hold';goal=self.task.goal
        elif desired=='recovery' and self.demand.ammunition_only:driver='ammo_supply_rule';goal=self.task.goal
        else:
            driver='recovery_network' if desired=='recovery' else 'chase_network'
            if driver!=self.previous_driver:self.h[desired].zero_()
            inp=np.concatenate([obs,self.task.vector()]).astype(np.float32) if desired=='recovery' else obs
            with torch.no_grad():dist,_,self.h[desired]=self.models[desired](torch.from_numpy(inp)[None,None],self.h[desired])
            goal=decode(dist.mean[0,0].numpy(),inp)
        self.previous_driver=driver;self.action_source=driver
        if goal is None:
            p=localization(obs);return np.zeros(2,np.float32) if p is None else np.asarray(p,np.float32)
        return np.asarray(goal,np.float32)

    def audit(self):return dict(action_source=self.action_source,resource=self.demand.audit(),return_enabled=self.return_enabled,route_enabled=self.route_enabled)
