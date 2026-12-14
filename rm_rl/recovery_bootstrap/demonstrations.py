from concurrent.futures import ProcessPoolExecutor,as_completed
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from rm_rl.continuous_tasks.common import write,digest
from rm_rl.continuous_recovery.env import contains
from rm_rl.waypoint.protocol27 import value
from .env import RecoveryEnv,Teacher
from .common import inverse_decode


def collect_one(c,job,out):
    torch.set_num_threads(1);root=Path(out);root.mkdir(parents=True,exist_ok=True)
    key=f"{job['course']}-{job['seed']}-{job['side']}";path=root/(key+'.json')
    if path.exists():
        result=json.loads(path.read_text())
        if digest(root/(key+'.npz'))!=result['data_sha256']:raise ValueError('Demonstration changed')
        return result
    env=RecoveryEnv(c,job['course']);data={k:[] for k in ('obs','goal','latent','start','weight')}
    try:
        row=env.reset(job['seed'],job['side']);teacher=Teacher(env.guard.arena,env.guard)
        while True:
            obs=row['obs'];goal=teacher.predict(obs)
            xy=[value(obs,'ally.7.'+k) for k in ('x','y')]
            inside=all(v is not None for v in xy) and contains(xy,teacher.zone)
            weight=(4. if not data['obs'] else (1. if inside else 2.)) if row['decision_active'] else 0.
            for field,value_ in dict(obs=obs,goal=goal,latent=inverse_decode(goal,obs),start=float(row['rnn_reset']),weight=weight).items():data[field].append(value_)
            row=env.step(goal)
            if row['done']:break
        np.savez_compressed(root/(key+'.npz'),**{k:np.asarray(v,np.float32) for k,v in data.items()})
        result=dict(job=job,execution=c['execution'],metrics=row['episode'],decisions=len(data['obs']),
                    data_file=str(root/(key+'.npz')),data_sha256=digest(root/(key+'.npz')),
                    teacher_inputs='Received own XY plus public supply polygon and static guard only; held goal.',
                    oracle_actor_inputs=False,success_filter='RealHP gain, >=80%HP, no weak; audit only')
        write(path,result);return result
    finally:env.close()


def collect(c,root,log):
    root=Path(root);rows=[];required=c['demo_trajectories']//2
    pairs=[]
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        for begin in range(0,c['demo_max_attempts']//2,8):
            count=min(8,c['demo_max_attempts']//2-begin,required-len(pairs))
            if count<=0:break
            jobs=[dict(seed=c['train_seed_start']+101*i,side=side,course='edge' if i%2==0 else 'near') for i in range(begin,begin+count) for side in ('red','blue')]
            futures=[pool.submit(collect_one,c,j,str(root/'episodes')) for j in jobs]
            for f in as_completed(futures):
                rows.append(f.result());write(root/'all_attempts.json',rows)
                log(status='collecting_demonstrations',completed=len(rows),successful=sum(r['metrics']['recovered'] for r in rows),target=c['demo_trajectories'])
            for i in range(begin,begin+count):
                pair=[r for r in rows if r['job']['seed']==c['train_seed_start']+101*i]
                if len(pair)==2 and all(r['metrics']['recovered'] and r['metrics']['deaths']==0 for r in pair):pairs.append(pair)
            if len(pairs)>=required:break
    selected=[r for pair in pairs[:required] for r in pair]
    write(root/'selected.json',selected)
    result=dict(passed=len(selected)==c['demo_trajectories'],attempted=len(rows),selected=len(selected),
                independent_layout_seeds=len(selected)//2,decisions=sum(r['decisions'] for r in selected),
                failures=sum(not r['metrics']['recovered'] for r in rows))
    write(root/'summary.json',result)
    if not result['passed']:raise RuntimeError('Not enough real successful demonstration pairs')
    return selected
