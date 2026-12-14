"""Frozen old near40/chase12 conditions remain an independent regression gate."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from rm_rl.continuous_tasks.common import write
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_recovery.model import load as load_old
from rm_rl.recovery_bootstrap.evaluate import one as old_one,recovery_jobs
from .model import load
from .task import Task
from .navigation import Planner,install_executor
from .boundary import Boundary


def candidate_one(c,job,checkpoint):
    from collections import Counter
    from rm_rl.specialist7.chase import ChaseEnv
    from rm_rl.recovery_bootstrap.env import RecoveryEnv
    torch.set_num_threads(1)
    env=ChaseEnv(c) if c['kind']=='chase' else RecoveryEnv({**c,'execution':'original'},job['course'])
    model,_=load(checkpoint);hidden=torch.zeros(1,c['hidden'])
    try:
        row=env.reset(job['seed'],job['side']);env.planner=Planner(env.guard,env.side);env.execution_counts=Counter()
        task=Task(c['kind'],env.planner,env.frame['time'],120. if c['kind']=='recovery' else 60.,(7,))
        env.command=Boundary(c,task);install_executor(env)
        while True:
            task.update(row['obs'],env.frame['time']);obs=np.concatenate([row['obs'][:334],task.vector()]).astype(np.float32)
            if row['rnn_reset']:hidden.zero_()
            with torch.no_grad():dist,_,hidden=model(torch.from_numpy(obs)[None,None],hidden)
            row=env.step(decode(dist.mean[0,0].numpy(),obs))
            if row['done']:return dict(job=job,metrics=row['episode'])
    finally:env.close()


def retention(c,checkpoint,out,log=None):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    old=json_cfg(c)
    if c['kind']=='recovery':conditions=recovery_jobs(old)
    else:conditions=[dict(course='chase',seed=old['dev_seed_start']+60000+101*i,side=side) for i in range(6) for side in ('red','blue')]
    rows=[];baselines=[]
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        fs={pool.submit(candidate_one,c,j,checkpoint):'candidate' for j in conditions}
        source=c['current_recovery'] if c['kind']=='recovery' else None
        fs.update({pool.submit(old_one,{**old,'execution':'original'},j,str(root.parent.parent.parent/'frozen_retention'),source):'baseline' for j in conditions})
        for f in as_completed(fs):
            result=f.result();(rows if fs[f]=='candidate' else baselines).append(result)
    if c['kind']=='recovery':
        good=sum(r['metrics']['recovered'] for r in rows);base=sum(r['metrics']['recovered'] for r in baselines)
        deaths=sum(r['metrics']['deaths'] for r in rows);passed=good>=max(36,base-2) and deaths==0
    else:
        good=sum(r['metrics']['kill_success'] for r in rows);base=sum(r['metrics']['kill_success'] for r in baselines)
        deaths=sum(r['metrics']['own_death'] for r in rows)
        base_deaths=sum(r['metrics']['own_death'] for r in baselines)
        damage=np.mean([r['metrics']['damage_dealt_per_alive_min'] for r in rows]);base_damage=np.mean([r['metrics']['damage_dealt_per_alive_min'] for r in baselines])
        passed=good>=base-1 and deaths<=base_deaths+1 and damage>=.95*base_damage
    result=dict(passed=bool(passed),n=len(rows),successes=good,baseline_successes=base,deaths=deaths)
    write(root/'results.json',dict(candidate=rows,baseline=baselines));write(root/'gate.json',result)
    if log:log(status='retention_validation',**result)
    return result


def json_cfg(c):
    import json
    return json.loads((Path(__file__).resolve().parents[2]/'configs/radar/recovery_bootstrap_v1.json').read_text())
