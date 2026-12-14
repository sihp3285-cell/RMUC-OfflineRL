"""Independent seeds; skill-specific hard gates; no combined HP/ammo metric."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import random
import statistics
import numpy as np
import torch
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_scratch.train import load_model
from rm_rl.continuous_tasks.common import write,digest
from rm_rl.waypoint import protocol27 as protocol
from .control import RecoveryLatch
from .env import closest,contains
from .model import load
from .runtime import create_env,normalize


def run_one(c,stage,seed,side,checkpoint,mode,path,signature):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(0)
    env=create_env(c,stage,seed);original,_=load_model(c['source'])
    model=None if checkpoint is None else load(checkpoint)[0]
    old_h=torch.zeros(1,original.hidden);h=old_h.clone()
    latch=RecoveryLatch(**c['recovery_latch'],return_polygons=[model.polygons[1],model.polygons[2]] if model is not None else None)
    try:
        row=env.reset(seed,side,'combat') if stage=='chase' else env.reset(seed,side)
        row=normalize(row,env,stage,True)
        destination=Path(path)/f'{stage}-{seed}-{side}-{mode}.json';destination.parent.mkdir(parents=True,exist_ok=True)
        if destination.exists():raise ValueError('Evaluation result exists')
        with gzip.open(destination.with_suffix('.jsonl.gz'),'wt',compresslevel=1) as f:
            while True:
                obs=torch.from_numpy(row['obs'])[None,None]
                starts=torch.tensor([[float(row.get('rnn_reset',False))]])
                with torch.no_grad():
                    old_dist,_,old_h=original(obs,old_h,starts=starts)
                    goal=decode(old_dist.mean[0,0].numpy(),row['obs'])
                    if model is not None:
                        dist,_,h=model(obs,h,starts=starts)
                        use=(True if mode=='chase_candidate' else
                             latch.update(row['obs'],row['time']) if stage=='chase' else row['use_recovery'])
                        if use:goal=decode(dist.mean[0,0].numpy(),row['obs'])
                if mode=='positive_control':
                    x,y=(protocol.value(row['obs'],f'ally.7.{k}') for k in ('x','y'))
                    if x is not None and y is not None:
                        if row['use_recovery'] and not env.latch.returning:
                            p=closest((x,y),env.supply)
                            center=np.asarray(env.supply['polygon']).mean(0)
                            # A changing interior point for mechanism verification,
                            # not a teacher label or a deployed fixed anchor.
                            goal=p+.6*(center-p)/max(.6,np.linalg.norm(center-p))
                            if contains((x,y),env.supply):goal=np.asarray([x,y])
                        else:
                            # Return to an interior location of an actual task
                            # polygon, even if the only enemy died during recovery.
                            choices=[]
                            for z in env.home:
                                vertices=np.asarray(z['polygon']);lo=vertices.min(0);hi=vertices.max(0)
                                for xx in np.linspace(lo[0],hi[0],18):
                                    for yy in np.linspace(lo[1],hi[1],30):
                                        p=np.array([xx,yy])
                                        if contains(p,z) and env.guard.valid(p) and np.linalg.norm(closest(p,z)-p)>.35:
                                            choices.append(p)
                            if not choices:raise RuntimeError('No valid task polygon interior')
                            goal=min(choices,key=lambda p:np.linalg.norm(p-[x,y]))
                            if any(contains((x,y),z) for z in env.home):goal=np.array([x,y])
                row=normalize(env.step(goal,trace=True),env,stage)
                f.write(__import__('json').dumps(row['trace'],allow_nan=False)+'\n')
                if row['done']:break
        result=dict(stage=stage,seed=seed,side=side,mode=mode,metrics=row['episode'],fingerprint=signature)
        write(destination,result);return result
    finally:env.close()


def summarize(rows,stage):
    m=[r['metrics'] for r in rows];n=len(m)
    result=dict(n=n,own_deaths=sum(x.get('own_dead',False) for x in m))
    if stage=='chase':
        result.update(kills=sum(x['target_dead'] for x in m),damage=statistics.mean(x['target_damage'] for x in m),
                      damage_taken=statistics.mean(x['damage_taken'] for x in m),
                      unresolved=statistics.mean(x['invalid_fraction'] for x in m))
    else:
        times=[x['recovered_at'] for x in m if x['recovered_at'] is not None]
        result.update(recovered=sum(x['recovered'] for x in m),rejoined=sum(x['rejoined'] for x in m),
                      recovery_rate=sum(x['recovered'] for x in m)/n,rejoin_rate=sum(x['rejoined'] for x in m)/n,
                      mean_recovery_s=statistics.mean(times) if times else None,
                      unresolved=statistics.mean(x['unresolved_fraction'] for x in m),
                      entered_supply=sum(x['entered_supply'] for x in m))
    result['effective_invalid']=max(x['effective_invalid_fraction'] for x in m)
    return result


def evaluate(c,stage,checkpoint,mode,out,signature,test=False,small=False):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    contract=dict(fingerprint=signature,stage=stage,checkpoint_sha256=digest(checkpoint or c['source']),mode=mode,test=test,small=small)
    if (root/'eval_contract.json').exists():
        if json.loads((root/'eval_contract.json').read_text())!=contract:raise ValueError('Evaluation contract changed')
    else:write(root/'eval_contract.json',contract)
    start=(c['test_seed_start'] if test else c['dev_seed_start'])+('chase','near','far','pressure').index(stage)*10000
    jobs=[(start+101*i,side) for i in range(1 if small else 6) for side in ('red','blue')]
    rows=[];pending_jobs=[]
    for seed,side in jobs:
        path=root/f'{stage}-{seed}-{side}-{mode}.json'
        if path.exists():
            result=json.loads(path.read_text())
            if result['fingerprint']!=signature:raise ValueError('Evaluation receipt differs')
            rows.append(result)
        else:pending_jobs.append((seed,side))
    with ProcessPoolExecutor(max_workers=min(c['eval_workers'],len(jobs)),mp_context=mp.get_context('spawn')) as pool:
        pending=[pool.submit(run_one,c,stage,seed,side,checkpoint,mode,str(root),signature) for seed,side in pending_jobs]
        for future in as_completed(pending):
            rows.append(future.result());write(root/'results.json',rows)
    report=summarize(rows,stage);write(root/'summary.json',report);return report


def passed(report,stage,c,baseline=None):
    legal=report['effective_invalid']==0 and report['unresolved']<=c['gates']['max_unresolved']
    if stage=='chase':
        return legal and report['kills']>=baseline['kills'] and report['damage']>=.95*baseline['damage'] and report['own_deaths']<=baseline['own_deaths']
    return legal and report['recovery_rate']>=c['gates'][stage+'_recovery'] and (stage=='near' or report['rejoin_rate']>=c['gates'][stage+'_rejoin'])


def score(report,stage):
    if stage=='chase':return report['kills']+report['damage']/1000.-report['own_deaths']-.5*report['unresolved']
    return report['recovery_rate']+(.5*report['rejoin_rate'] if stage!='near' else 0.)-.2*report['own_deaths']/report['n']-.1*report['unresolved']
