"""Only run after specialist/held-out/chase gates; new matched baselines."""
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import json
import multiprocessing as mp
from pathlib import Path
import random
import numpy as np
import torch
from rm_rl.specialist7.env import Env
from rm_rl.specialist7.policy import Controller
from rm_rl.specialist7.evaluate import aggregate,promotion
from rm_rl.specialist7.quality import composition_quality
from rm_rl.continuous_recovery.control import RecoveryLatch
from rm_rl.continuous_tasks.common import write,digest
from .boundary import install


def one(c,job,label,recovery,out):
    torch.set_num_threads(1);random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(0)
    root=Path(out)/label/f"{job['opponent']}-{job['seed']}-{job['side']}";root.mkdir(parents=True,exist_ok=True)
    if (root/'result.json').exists():
        r=json.loads((root/'result.json').read_text())
        if r['recovery_sha256']!=(digest(recovery) if recovery else None) or digest(root/'trace.jsonl.gz')!=r['trace_sha256']:raise ValueError('Full match cache changed')
        return r
    local=dict(c)
    if label=='v3':local['hysteresis']=dict(deadband=0.,confirm_s=0.,min_hold_s=0.,cluster_radius=1.)
    env=Env(local);controller=Controller(c,label,recovery=recovery if label=='candidate' else None)
    if label=='candidate':controller.recovery=RecoveryLatch(**c['recovery_latch'],return_polygons=[])
    try:
        row=env.reset(job['seed'],job['side'],'full',family='full',opponent=job['opponent'],teammate=c['baseline'],horizon=420)
        install(env,local);row=env.observation();env.keep_native_trace=True
        with gzip.open(root/'trace.jsonl.gz.tmp','wt',compresslevel=1) as f:
            while True:
                row=env.step(controller.predict(env,row),trace=True);row['trace']['mode']=controller.mode
                f.write(json.dumps(row['trace'],allow_nan=False)+'\n')
                if row['done']:break
        if not row['episode']['finished']:raise AssertionError('Full match did not finish')
        (root/'trace.jsonl.gz.tmp').replace(root/'trace.jsonl.gz')
        result=dict(job=job,policy=label,metrics=row['episode'],mode_switches=controller.switches,
                    recovery_sha256=digest(recovery) if recovery else None,trace_sha256=digest(root/'trace.jsonl.gz'),execution=c['execution'],
                    candidate_selector='HP latch: recover until receivedHP>=80% confirmed2s, then frozen chase; return-to-home learning not claimed')
        write(root/'result.json',result);return result
    finally:env.close()


def compare(c,recovery,out,log):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    jobs=[dict(seed=c['dev_seed_start']+50000+1010*i,side=side,opponent=opponent) for i,opponent in enumerate(c['opponents']) for side in ('red','blue')]
    if len(jobs)*4>c['full_match_budget']:raise ValueError('Full-match budget exceeded')
    rows=[]
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        fs=[pool.submit(one,c,j,label,recovery if label=='candidate' else None,str(root)) for j in jobs for label in ('chase','candidate','v3','original_recovery')]
        for f in as_completed(fs):
            rows.append(f.result());write(root/'results.json',rows);write(root/'progress.json',dict(completed=len(rows),total=len(fs)))
            log(status='full_match_development',completed=len(rows),total=len(fs))
    summary=aggregate(rows);write(root/'summary.json',summary)
    gate=promotion(summary['candidate'],summary);gate['functional_and_group_quality']=composition_quality([r for r in rows if r['policy']=='candidate'],rows)
    gate['passed']=gate['passed'] and gate['functional_and_group_quality']['passed'];write(root/'gate.json',gate)
    return dict(summary=summary,gate=gate,n=len(rows),independent_final_test=False)
