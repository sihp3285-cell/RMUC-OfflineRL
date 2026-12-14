"""Independent expert memories; protocol-only mode arbitration is explicit."""
import numpy as np
import torch
from rm_rl.continuous_recovery.model import load
from rm_rl.continuous_scratch.train import load_model
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_tasks.evaluate import Frozen
from rm_rl.waypoint.protocol27 import value
from rm_rl.continuous_recovery.control import RecoveryLatch


class Controller:
    def __init__(self,c,label,recovery=None,defense=None):
        self.label=label; self.c=c; self.models={}; self.h={}; self.mode='chase'; self.since=0.; self.defense_seen=None
        self.previous_mode=None; self.switches=0
        if label=='v3':self.v3=Frozen(c,'v3',c['v3']); return
        self.models['chase']=(load_model(c['source'])[0] if label=='original_recovery' else load(c['chase'])[0])
        if label=='original_recovery':recovery=c['old_recovery']
        if recovery:self.models['recovery']=load(recovery)[0]
        if defense:self.models['defense']=load(defense)[0]
        self.h={key:torch.zeros(1,m.hidden) for key,m in self.models.items()}
        polygons=load(c['chase'])[0].polygons
        self.recovery=RecoveryLatch(**c['recovery_latch'],return_polygons=[polygons[1],polygons[2]])

    def choose(self,obs,now):
        recovering=self.recovery.update(obs,now) if 'recovery' in self.models else False
        enemy=[value(obs,'ally.outpost.enemy_control_'+k) for k in ('full','temporary')]
        danger=any(x is not None and x>.5 for x in enemy)
        if danger:
            if self.defense_seen is None:self.defense_seen=now
        else:self.defense_seen=None
        next_mode='recovery' if recovering else ('defense' if 'defense' in self.models and self.defense_seen is not None and now-self.defense_seen>=1. else 'chase')
        if next_mode!=self.mode and (next_mode=='recovery' or now-self.since>=3.):
            self.mode=next_mode;self.since=now;self.switches+=1
        return self.mode

    def predict(self,env,row,defense_goal=None):
        if self.label=='v3':return self.v3.predict(env,row)
        now=float(env.frame['time']); obs=row['obs'];self.choose(obs,now)
        if not row['decision_active']:
            for h in self.h.values():h.zero_()
            self.previous_mode=None;return np.zeros(2,np.float32)
        # All branches consume actual shared command history; each has separate GRU.
        # Entry resets are identically used in skill training and evaluation.
        if row['rnn_reset'] or self.previous_mode!=self.mode:self.h[self.mode].zero_()
        self.previous_mode=self.mode
        if self.mode=='defense' and defense_goal is not None:return np.asarray(defense_goal,np.float32)
        with torch.no_grad():
            d,_,self.h[self.mode]=self.models[self.mode](torch.from_numpy(obs)[None,None],self.h[self.mode])
        return decode(d.mean[0,0].numpy(),obs)
