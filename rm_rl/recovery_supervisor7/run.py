"""Frozen-weight, staged supervision repairs; never starts training."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import gzip
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import time
import traceback
import numpy as np
import torch
from rm_rl.continuous_tasks.common import ROOT,write,digest
from rm_rl.specialist7.env import Env
from rm_rl.goal_contract7.navigation import Planner,install_executor
from rm_rl.fullmatch_pilot7.run import report,event,verify
from .policy import Controller

VARIANTS={'resources':(False,False),'resources_return':(True,False),'all_fixes':(True,True)}


def attach(env,c):
    env.planner=Planner(env.guard,env.side,c['lineup']['7'])
    env.execution_counts=Counter();install_executor(env)


def one(c,job,label,signature,kind='full'):
    torch.set_num_threads(1);random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(0)
    verify(c);root=Path(c['output'])/('games' if kind=='full' else 'regression')/label/f"{job.get('course',job.get('opponent'))}-{job['seed']}-{job['side']}"
    root.mkdir(parents=True,exist_ok=True)
    identity=dict(signature=signature,job=job,label=label,kind=kind)
    if (root/'result.json').exists():
        result=json.loads((root/'result.json').read_text())
        if result['identity']!=identity or digest(root/'trace.jsonl.gz')!=result['trace_sha256']:raise ValueError('Changed cache')
        return result
    if kind=='full':env=Env(c)
    elif kind=='chase':
        from rm_rl.specialist7.chase import ChaseEnv
        env=ChaseEnv(c)
    else:
        from rm_rl.recovery_bootstrap.env import RecoveryEnv
        env=RecoveryEnv({**c,'execution':'original'},job['course'])
    policy=Controller(c,*VARIANTS[label]);start=time.monotonic()
    try:
        row=env.reset(job['seed'],job['side'],'full',family='full',opponent=job['opponent'],teammate=c['baseline'],horizon=420) if kind=='full' else env.reset(job['seed'],job['side'])
        attach(env,c);env.keep_native_trace=True
        with gzip.open(root/'trace.jsonl.gz.tmp','wt',compresslevel=1) as f:
            while True:
                before=float(env.frame['time']);goal=policy.predict(env,row)
                decision=dict(time=before,mode=policy.mode,supervision=policy.audit(),task=policy.task.audit() if policy.task else None)
                row=env.step(goal,trace=True);row['trace']['decision']=decision
                for key in ('route_unavailable','task_failed','local_replan','local_replan_exhausted'):
                    env.execution_counts[key]+=bool(env.command.last.get(key))
                f.write(json.dumps(row['trace'],allow_nan=False)+'\n')
                if env.steps%20==0 or row['done']:
                    f.flush();write(root/'live.json',dict(game=job,label=label,game_time_s=env.frame['time']-env.start,
                        steps=env.steps,mode=policy.mode,task=decision['task'],wall_s=time.monotonic()-start,done=bool(row['done'])))
                if row['done']:break
        if kind=='full' and not row['episode']['finished']:raise AssertionError('Truncated full game')
        (root/'trace.jsonl.gz.tmp').replace(root/'trace.jsonl.gz')
        result=dict(identity=identity,job=job,policy=label,metrics=row['episode'],events=policy.events,
            mode_switches=policy.switches,trace_sha256=digest(root/'trace.jsonl.gz'),execution_counts=dict(env.execution_counts),
            wall_s=time.monotonic()-start,is_complete_game=kind=='full')
        write(root/'result.json',result);return result
    except BaseException:
        write(root/'failure.json',dict(error=traceback.format_exc()));raise
    finally:env.close()


def init(c,config):
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    prior=Path(c['baseline_run']);old_manifest=prior/'manifest.json'
    hashes=json.loads(old_manifest.read_text())['hashes'].copy();hashes[str(old_manifest)]=digest(old_manifest)
    paths=list((ROOT/'rm_rl/recovery_supervisor7').glob('*.py'))+list((ROOT/'tests/recovery_supervisor7').glob('*.py'))+[Path(config).resolve(),prior/'results.json',ROOT/'rm_runs/radar27_recovery_bootstrap_v1/execution/original/summary.json']
    for p in paths:hashes[str(p)]=digest(p)
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    if (root/'manifest.json').exists():
        if json.loads((root/'manifest.json').read_text())['signature']!=signature:raise ValueError('Changed run cannot resume')
    else:
        write(root/'manifest.json',dict(signature=signature,hashes=hashes))
        shutil.copytree(ROOT/'rm_rl/recovery_supervisor7',root/'source/recovery_supervisor7',ignore=shutil.ignore_patterns('__pycache__'))
    verify(c);write(root/'resolved_config.json',c)
    baseline=[r for r in json.loads((prior/'results.json').read_text()) if r['policy']=='new_recovery']
    for r in baseline:
        j=r['job'];trace=prior/'games/new_recovery'/f"{j['opponent']}-{j['seed']}-{j['side']}"/'trace.jsonl.gz'
        if digest(trace)!=r['trace_sha256']:raise ValueError('Changed baseline trace')
    write(root/'baseline_import.json',dict(source=str(prior),new_games=False,rows=baseline))
    return root,signature,baseline


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=json.loads(Path(a.config).read_text())
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=True);lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    root,signature,baseline=init(c,a.config);write(root/'RUNNING',dict(pid=os.getpid(),purpose='frozen_supervision_repair_validation'))
    write(root/'plan.json',dict(new_full_games=18,regression_recovery=40,regression_chase=12,variants=VARIANTS,
        training=False,automatic_promotion=False,old50_resumed=False,independent_final_test=False))
    try:
        old=json.loads((ROOT/'configs/radar/recovery_bootstrap_v1.json').read_text())
        from rm_rl.recovery_bootstrap.evaluate import recovery_jobs
        jobs=[('recovery',j) for j in recovery_jobs(old)]
        jobs += [('chase',dict(course='chase',seed=old['dev_seed_start']+60000+101*i,side=s)) for i in range(6) for s in ('red','blue')]
        regression=[];event(root,status='regression',completed=0,total=len(jobs))
        with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
            fs=[pool.submit(one,c,j,'all_fixes',signature,kind) for kind,j in jobs]
            for f in as_completed(fs):
                regression.append(f.result());write(root/'regression_results.json',regression)
                event(root,status='regression',completed=len(regression),total=len(jobs))
        near=[r['metrics'] for r in regression if r['identity']['kind']=='recovery'];chase=[r['metrics'] for r in regression if r['identity']['kind']=='chase']
        gate=dict(recovery_n=len(near),recovery_successes=sum(r['recovered'] for r in near),recovery_deaths=sum(r['deaths'] for r in near),
            chase_n=len(chase),chase_kills=sum(r['kill_success'] for r in chase),chase_deaths=sum(r['own_death'] for r in chase),
            chase_damage_per_alive_min=float(np.mean([r['damage_dealt_per_alive_min'] for r in chase])))
        gate['recovery_passed']=gate['recovery_successes']>=38 and gate['recovery_deaths']==0
        chase_base=json.loads((ROOT/'rm_runs/radar27_recovery_bootstrap_v1/execution/original/summary.json').read_text())
        gate['chase_baseline']=chase_base
        gate['chase_passed']=gate['chase_kills']>=chase_base['kills']-1 and gate['chase_deaths']<=chase_base['deaths'] and gate['chase_damage_per_alive_min']>=.95*chase_base['damage_per_alive_min']
        write(root/'regression_summary.json',gate)
        if not gate['recovery_passed']:raise RuntimeError('Recovery regression failed; full games not opened')
        rows=[];event(root,status='full_match_running',completed=0,total=18)
        with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
            fs=[pool.submit(one,c,j,label,signature) for j in c['conditions'] for label in VARIANTS]
            for f in as_completed(fs):
                rows.append(f.result());write(root/'results.json',rows);write(root/'summary_partial.json',report(rows))
                event(root,status='full_match_running',completed=len(rows),total=18,last=dict(job=rows[-1]['job'],label=rows[-1]['policy'],win=rows[-1]['metrics']['win']))
        verify(c);summary=report(rows+baseline);write(root/'summary.json',summary)
        write(root/'complete.json',dict(n=18,regression=gate,promoted=False,summary=summary))
        event(root,status='complete',completed=len(rows),total=18)
    except BaseException:
        write(root/'failure.json',dict(error=traceback.format_exc()));event(root,status='failed',error=traceback.format_exc());raise
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
