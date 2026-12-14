"""Fresh complete games and replayable, separately attributed support ablations."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import time
import numpy as np
import torch
from rm_rl.continuous_tasks.common import ROOT,write,digest
from rm_rl.specialist7.env import Env
from rm_rl.goal_contract7.navigation import Planner,install_executor
from rm_rl.fullmatch_pilot7.run import controller as before_controller
from rm_rl.recovery_supervisor7.policy import Controller as Repair
from rm_rl.recovery_fullprobe7.run import summary
from .integration_v2 import Controller


def verify(c):
    m=json.loads((Path(c['output'])/'manifest.json').read_text())
    changed=[p for p,h in m['hashes'].items() if digest(p)!=h]
    if changed:raise RuntimeError('Frozen inputs changed: '+repr(changed))


def one(c,job,label,signature):
    torch.set_num_threads(1);random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(0);verify(c)
    root=Path(c['output'])/'games'/label/f"{job['opponent']}-{job['seed']}-{job['side']}";root.mkdir(parents=True,exist_ok=True)
    identity=dict(signature=signature,job=job,label=label)
    if (root/'result.json').exists():
        r=json.loads((root/'result.json').read_text())
        if r['identity']!=identity or digest(root/'trace.jsonl.gz')!=r['trace_sha256']:raise ValueError('Changed game cache')
        return r
    env=Env(c)
    if label=='new_recovery':policy=before_controller(c,label)
    elif label=='resources_return':policy=Repair(c,True,False)
    else:policy=Controller(c,handoff=c.get('handoff_enabled',label!='conditional'),cross_checkpoint=c.get('cross_checkpoint') if label=='cross' else None)
    start=time.monotonic()
    try:
        row=env.reset(job['seed'],job['side'],'full',family='full',opponent=job['opponent'],teammate=c['baseline'],horizon=420)
        env.planner=Planner(env.guard,env.side,c['lineup']['7']);env.execution_counts=Counter();install_executor(env);env.keep_native_trace=True
        with gzip.open(root/'trace.jsonl.gz.tmp','wt',compresslevel=1) as f:
            while True:
                goal=policy.predict(env,row)
                decision=dict(time=env.frame['time'],mode=policy.mode,supervision=policy.audit() if hasattr(policy,'audit') else None,
                              task=policy.task.audit() if policy.task else None)
                row=env.step(goal,trace=True);row['trace'].update(mode=policy.mode,decision=decision,task=policy.task.audit() if policy.task else None)
                f.write(json.dumps(row['trace'],allow_nan=False)+'\n')
                if env.steps%20==0 or row['done']:
                    f.flush();write(root/'live.json',dict(label=label,game=job,game_time_s=env.frame['time'],mode=policy.mode,done=bool(row['done'])))
                if row['done']:break
        if not row['episode']['finished']:raise AssertionError('Not a natural full game')
        (root/'trace.jsonl.gz.tmp').replace(root/'trace.jsonl.gz')
        r=dict(identity=identity,job=job,policy=label,metrics=row['episode'],mode_switches=policy.switches,
               events=getattr(policy,'events',[]),trace_sha256=digest(root/'trace.jsonl.gz'),is_complete_game=True,wall_s=time.monotonic()-start)
        write(root/'result.json',r);return r
    finally:env.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=json.loads(Path(a.config).read_text());root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    parent=ROOT/'rm_runs/radar27_recovery_fullprobe7_v1';hashes=json.loads((parent/'manifest.json').read_text())['hashes'].copy()
    files=[*Path(__file__).parent.glob('*.py'),Path(a.config).resolve()]
    if c.get('cross_checkpoint'):files += [Path(c['cross_checkpoint']),Path(__file__).with_name('mission.py')]
    hashes.update({str(p.resolve()):digest(p) for p in files});signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    if (root/'manifest.json').exists() and json.loads((root/'manifest.json').read_text())['signature']!=signature:raise ValueError('Changed run; use a new directory')
    write(root/'manifest.json',dict(signature=signature,hashes=hashes));write(root/'resolved_config.json',c);verify(c)
    rows=[]
    if c.get('import_probe_baselines'):
        for r in json.loads((parent/'results.json').read_text()):
            j=r['job'];path=parent/'games'/r['policy']/f"{j['opponent']}-{j['seed']}-{j['side']}"/'trace.jsonl.gz'
            if digest(path)!=r['trace_sha256']:raise ValueError('Imported trace changed')
            rows.append({**r,'imported_from':str(path)})
        write(root/'imported_results.json',rows)
    work=[(j,label) for j in c['conditions'] for label in c['systems']];write(root/'RUNNING',dict(purpose='support_ablation'))
    def progress(status,completed):
        write(root/'progress.json',dict(status=status,completed=completed,total=len(work),imported=len(rows)-completed))
        write(root/'results.json',rows);write(root/'summary_partial.json',summary(rows) if rows else {})
    try:
        progress('running',0)
        with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(one,c,j,label,signature) for j,label in work]
            for n,f in enumerate(as_completed(futures),1):rows.append(f.result());progress('running',n)
        verify(c);s=summary(rows);write(root/'summary.json',s);write(root/'complete.json',dict(new_games=len(work),summary=s,promoted=False));progress('complete',len(work))
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
