"""Paired ablations, fixed development budget, one frozen final comparison."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import random
import numpy as np
import torch
from rm_rl.specialist7.env import Env
from rm_rl.specialist7.policy import Controller as FrozenController
from rm_rl.specialist7.evaluate import aggregate
from rm_rl.specialist7.quality import composition_quality
from rm_rl.continuous_recovery.control import RecoveryLatch
from rm_rl.continuous_tasks.common import write,digest
from rm_rl.continuous_scratch.model import decode
from .model import load
from .task import Task
from .boundary import Boundary
from .navigation import Planner,install_executor


class Controller(FrozenController):
    def __init__(self,c,spec):
        super().__init__(c,'candidate',recovery=c['current_recovery'])
        self.new=set();self.task=None;self.session_start=0.;self.retries=0
        self.recovery=RecoveryLatch(**c['recovery_latch'],return_polygons=[])
        for kind in ('chase','recovery'):
            if spec.get(kind):self.models[kind]=load(spec[kind])[0];self.new.add(kind)

    def predict(self,env,row,defense_goal=None):
        obs=row['obs'];now=float(env.frame['time']);self.choose(obs,now)
        entry=self.previous_mode!=self.mode or row['rnn_reset']
        if entry:
            self.h[self.mode].zero_();self.session_start=now;self.retries=0
            self.task=Task(self.mode,env.planner,now,120. if self.mode=='recovery' else (60. if self.mode in self.new else 1e9),
                (1,3,4,7) if self.mode in self.new else ())
        self.previous_mode=self.mode
        if not row['decision_active']:
            for h in self.h.values():h.zero_()
            self.previous_mode=None;return np.zeros(2,np.float32)
        self.task.update(obs,now)
        # One bounded recovery replan; coordinate refreshes do not restart it.
        if self.task.phase=='failed' and self.mode=='recovery' and self.retries<1 and now-self.session_start<150.:
            self.retries+=1;self.task=Task('recovery',env.planner,now,180.-(now-self.session_start),())
            self.task.replans=self.retries;self.task.update(obs,now)
            center=np.asarray(self.task.zone['polygon']).mean(0)
            if env.planner.safe.valid(center):self.task.goal=center.astype(np.float32)
        if not isinstance(env.command,Boundary):
            previous=env.command;env.command=Boundary(self.c,self.task)
            for key in ('filter','raw','rejected','previous_xy','previous_t'):
                setattr(env.command,key,getattr(previous,key))
        env.command.task=self.task
        inp=np.concatenate([obs[:334],self.task.vector()]).astype(np.float32) if self.mode in self.new else obs[:334]
        with torch.no_grad():dist,_,self.h[self.mode]=self.models[self.mode](torch.from_numpy(inp)[None,None],self.h[self.mode])
        return decode(dist.mean[0,0].numpy(),inp)


def one(c,job,label,spec,out):
    torch.set_num_threads(1);random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(0)
    root=Path(out)/label/f"{job['opponent']}-{job['seed']}-{job['side']}";root.mkdir(parents=True,exist_ok=True)
    identity=dict(job=job,label=label,weights={k:digest(v) for k,v in spec.items() if k in ('chase','recovery') and v})
    if (root/'result.json').exists():
        result=json.loads((root/'result.json').read_text())
        if result['identity']!=identity or digest(root/'trace.jsonl.gz')!=result['trace_sha256']:raise ValueError('Full-match cache changed')
        return result
    local=dict(c)
    if label=='v3':local['hysteresis']=dict(deadband=0.,confirm_s=0.,min_hold_s=0.,cluster_radius=1.)
    env=Env(local)
    if label=='v3':controller=FrozenController(local,'v3')
    elif label=='current':
        controller=FrozenController(local,'candidate',recovery=c['current_recovery'])
        controller.recovery=RecoveryLatch(**c['recovery_latch'],return_polygons=[])
    else:controller=Controller(local,spec)
    try:
        row=env.reset(job['seed'],job['side'],'full',family='full',opponent=job['opponent'],teammate=c['baseline'],horizon=420)
        env.keep_native_trace=True
        if label not in ('v3','current'):
            env.planner=Planner(env.guard,env.side,c['lineup']['7']);env.execution_counts=Counter();install_executor(env)
        with gzip.open(root/'trace.jsonl.gz.tmp','wt',compresslevel=1) as f:
            while True:
                goal=controller.predict(env,row);row=env.step(goal,trace=True)
                row['trace'].update(mode=controller.mode,task=controller.task.audit() if hasattr(controller,'task') and controller.task else None)
                f.write(json.dumps(row['trace'],allow_nan=False)+'\n')
                if row['done']:break
        if not row['episode']['finished']:raise AssertionError('Not a complete match')
        (root/'trace.jsonl.gz.tmp').replace(root/'trace.jsonl.gz')
        result=dict(identity=identity,job=job,policy=label,metrics=row['episode'],mode_switches=controller.switches,
            trace_sha256=digest(root/'trace.jsonl.gz'),execution_counts=dict(getattr(env,'execution_counts',{})))
        write(root/'result.json',result);return result
    finally:env.close()


def gate(rows,label,require_v3=True):
    summary=aggregate(rows);a=summary[label];b=summary['current'];reasons=[]
    if a['wins']<b['wins'] or (require_v3 and a['wins']<summary['v3']['wins']):reasons.append('Wins below reference')
    if a['deaths']>b['deaths'] or a['enemy_control_fraction']>b['enemy_control_fraction']:reasons.append('Deaths/control regression')
    if a['damage_dealt_per_alive_min']<.95*b['damage_dealt_per_alive_min']:reasons.append('Active damage below95%')
    groups=composition_quality([r for r in rows if r['policy']==label],
        [{**r,'policy':'chase'} for r in rows if r['policy']=='current'])
    return dict(passed=not reasons and groups['passed'],reasons=reasons,groups=groups,summary=a)


def compare(c,qualified,out,log):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    systems=dict(current={},execution={},v3={})
    for kind in ('chase','recovery'):
        if kind in qualified:systems['new_'+kind]={kind:qualified[kind]}
    if len(qualified)==2:systems['new_both']=qualified
    conditions=[dict(opponent=name,seed=c['dev_seed_start']+50000+1010*k+i,side=side)
        for i in range(2) for k,name in enumerate(c['opponents']) for side in ('red','blue')]
    write(root/'plan.json',dict(systems=systems,development=conditions,
        development_limit=120,final_limit=40,old50_resumed=False))
    rows=[];active=dict(systems)
    for stage,js in enumerate((conditions[:10],conditions[10:])):
        if stage and len(active)<=2:break
        with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
            fs=[pool.submit(one,c,j,label,spec,str(root/'development')) for j in js for label,spec in active.items()]
            for f in as_completed(fs):
                rows.append(f.result());write(root/'development_results.json',rows);log(status='full_development',completed=len(rows),maximum=120)
        if stage==0:
            quick={label:gate(rows,label) for label in systems if label not in ('current','v3')};write(root/'quick_gates.json',quick)
            active={label:spec for label,spec in systems.items() if label in ('current','v3') or quick[label]['passed']}
    write(root/'development_summary.json',aggregate(rows))
    finalists={label:gate(rows,label) for label in active if label not in ('current','v3') and sum(r['policy']==label for r in rows)==20}
    write(root/'development_gates.json',finalists)
    eligible=[label for label,decision in finalists.items() if decision['passed']]
    if not eligible:return dict(promoted=False,reason='No system passed full development',development_matches=len(rows),final_matches=0)
    best=max(eligible,key=lambda label:(finalists[label]['summary']['wins'],-finalists[label]['summary']['enemy_control_fraction'],
        finalists[label]['summary']['damage_dealt_per_alive_min']))
    write(root/'frozen_candidate.json',dict(label=best,spec=systems[best],weights={k:digest(v) for k,v in systems[best].items()}))
    heldout=[{**j,'seed':j['seed']+c['test_seed_start']-c['dev_seed_start']} for j in conditions];final=[]
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        fs=[pool.submit(one,c,j,label,systems[label],str(root/'final')) for j in heldout for label in ('current',best)]
        for f in as_completed(fs):
            final.append(f.result());write(root/'final_results.json',final);log(status='full_final_test',completed=len(final),maximum=40)
    decision=gate(final,best,False);write(root/'final_gate.json',decision)
    return dict(promoted=False,qualified_for_review=decision['passed'],selected=best,development_matches=len(rows),final_matches=len(final),
        reason='No deployment/model replacement is automatic')
