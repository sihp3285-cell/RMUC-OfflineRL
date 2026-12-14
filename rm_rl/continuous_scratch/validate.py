"""Small curriculum checks. Not a substitute for final full-match evaluation."""
import gzip
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import json
import statistics
import numpy as np
import torch
from rm_rl.waypoint import protocol27 as protocol
from .model import decode
from .env import Env
from .runtime import write


def curriculum_pass(stage,means,damaging_fraction,boundary=False):
    if stage=='approach':
        passed=means['success']>=.5 and means['distance_reduction']>=1.5
    elif stage=='track':
        passed=means['band_fraction']>=.3 and means['target_path_m']>=3 and means['path_length_m']>=3
    else:
        passed=damaging_fraction>=.5
    return bool(passed and means['invalid_fraction']<(.1 if boundary else .25)
                and (not boundary or means['effective_invalid_fraction']==0))


def episode(job):
    checkpoint,c,seed,side,stage,mode,out=job
    torch.set_num_threads(1)
    model=None
    if mode=='policy':
        from .train import load_model
        model,_=load_model(checkpoint)
        h=torch.zeros(1,model.hidden)
    env=Env(c);obs=env.reset(seed,side,stage)
    trace=[]
    try:
        while True:
            f=obs['obs']
            if mode=='policy':
                with torch.no_grad():
                    d,_,h=model(torch.from_numpy(f)[None,None],h)
                    goal=decode(d.sample(True)[0,0].numpy(),f)
            elif mode=='stay':
                goal=np.array([protocol.value(f,'ally.7.x') or 0.,protocol.value(f,'ally.7.y') or 0.],np.float32)
            elif mode=='follow_probe':
                # Feasibility control only, never training labels or demonstrations.
                x=protocol.value(f,f'enemy.{env.target_slot}.x');y=protocol.value(f,f'enemy.{env.target_slot}.y')
                ego=np.array([protocol.value(f,'ally.7.x') or 0.,protocol.value(f,'ally.7.y') or 0.])
                if x is None or y is None:goal=ego
                else:
                    enemy=np.array([x,y]);delta=ego-enemy;distance=float(np.linalg.norm(delta))
                    goal=enemy+delta/max(distance,1e-6)*3.2
            else:raise ValueError(mode)
            obs=env.step(goal,trace=True);trace.append(obs['trace'])
            if obs['done']:break
        result=obs['episode'];result['mode']=mode
        if out:
            path=Path(out)/f'{mode}-{stage}-{side}-{seed}.json';write(path,result)
            with gzip.open(path.with_suffix('.jsonl.gz'),'wt') as f:
                for row in trace:f.write(json.dumps(row,allow_nan=False)+'\n')
        return result
    finally:env.close()


def validate(checkpoint,c,stage,step,out):
    seed_offset=10000*c['curriculum'].index(stage) if c.get('validation_fixed_seeds') else step
    jobs=[(str(checkpoint),c,c['validation_seed_start']+seed_offset+i//2,('red','blue')[i%2],stage,'policy',str(out))
          for i in range(c['validation_matches'])]
    with ProcessPoolExecutor(max_workers=min(c['workers'],len(jobs)),mp_context=mp.get_context('spawn')) as pool:
        rows=list(pool.map(episode,jobs))
    keys=('success','band_fraction','distance_reduction','target_damage','target_path_m','path_length_m','invalid_fraction',
          'raw_invalid_fraction','projected_fraction','effective_invalid_fraction','startup_wait_s')
    means={k:statistics.mean(r.get(k,0) for r in rows) for k in keys}
    # Raw request quality stays visible and penalized during training. A
    # successfully repaired endpoint is not an execution failure.
    passed=curriculum_pass(stage,means,sum(r.get('target_damage',0)>0 for r in rows)/len(rows),bool(c.get('boundary')))
    report=dict(stage=stage,steps=step,matches=len(rows),means=means,passed=passed,
                raw_coordinate_quality_pass=means['raw_invalid_fraction']<.25,
                meaning='Curriculum screening only; consecutive passes required for promotion, no deployment claim.')
    write(Path(out)/'summary.json',report)
    return report
