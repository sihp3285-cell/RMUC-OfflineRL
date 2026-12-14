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
from rm_rl.specialist7.policy import Controller as Frozen
from rm_rl.specialist7.evaluate import aggregate
from rm_rl.continuous_recovery.control import RecoveryLatch
from rm_rl.goal_contract7.fullmatch import Controller as Candidate
from rm_rl.goal_contract7.navigation import Planner,install_executor
from rm_rl.goal_contract7.common import fingerprint as parent_fingerprint

LABELS=dict(current='上一轮组合',original_recovery='原模型＋恢复',v3='V3',execution='旧权重＋新执行',new_recovery='新版恢复组合')


def verify(c):
    manifest=json.loads((Path(c['output'])/'manifest.json').read_text())
    changed=[p for p,h in manifest['hashes'].items() if digest(p)!=h]
    if changed:raise RuntimeError('Frozen evaluation input changed: '+repr(changed))


def controller(c,label):
    if label=='v3':return Frozen(c,'v3')
    if label=='original_recovery':return Frozen(c,'original_recovery')
    if label=='current':
        policy=Frozen(c,'candidate',recovery=c['current_recovery'])
        policy.recovery=RecoveryLatch(**c['recovery_latch'],return_polygons=[]);return policy
    return Candidate(c,{'recovery':c['candidate_recovery']} if label=='new_recovery' else {})


def attach(env,c,label):
    if label in ('new_recovery','execution'):
        env.planner=Planner(env.guard,env.side,c['lineup']['7']);env.execution_counts=Counter();install_executor(env)


def one(c,job,label,signature,horizon=420,short=False):
    torch.set_num_threads(1);random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(0)
    verify(c);root=Path(c['output'])/('preflight' if short else 'games')/label/f"{job['opponent']}-{job['seed']}-{job['side']}"
    root.mkdir(parents=True,exist_ok=True)
    identity=dict(signature=signature,job=job,label=label,horizon=horizon)
    if (root/'result.json').exists():
        result=json.loads((root/'result.json').read_text())
        if result['identity']!=identity or digest(root/'trace.jsonl.gz')!=result['trace_sha256']:raise ValueError('Changed evaluation cache')
        return result
    local=dict(c)
    if label=='v3':local['hysteresis']=dict(deadband=0.,confirm_s=0.,min_hold_s=0.,cluster_radius=1.)
    env=Env(local);policy=controller(local,label);start=time.monotonic()
    try:
        row=env.reset(job['seed'],job['side'],'full',family='full',opponent=job['opponent'],teammate=c['baseline'],horizon=horizon)
        env.keep_native_trace=True;attach(env,local,label)
        with gzip.open(root/'trace.jsonl.gz.tmp','wt',compresslevel=1) as f:
            while True:
                goal=policy.predict(env,row);row=env.step(goal,trace=True)
                mode='v3_native_logic' if label=='v3' else policy.mode
                task=policy.task.audit() if hasattr(policy,'task') and policy.task else None
                if hasattr(env,'execution_counts'):
                    for key in ('task_override','route_unavailable','task_failed'):
                        env.execution_counts[key]+=bool(env.command.last.get(key))
                row['trace'].update(mode=mode,task=task)
                f.write(json.dumps(row['trace'],allow_nan=False)+'\n')
                if env.steps%20==0 or row['done']:
                    f.flush();write(root/'live.json',dict(game=job,label=label,game_time_s=env.frame['time']-env.start,
                        steps=env.steps,mode=mode,task=task,wall_s=time.monotonic()-start,done=bool(row['done'])))
                if row['done']:break
        if not short and not row['episode']['finished']:raise AssertionError('Full match was truncated')
        (root/'trace.jsonl.gz.tmp').replace(root/'trace.jsonl.gz')
        result=dict(identity=identity,job=job,policy=label,metrics=row['episode'],mode_switches=policy.switches,
            trace_sha256=digest(root/'trace.jsonl.gz'),execution_counts=dict(getattr(env,'execution_counts',{})),wall_s=time.monotonic()-start,
            is_complete_game=not short)
        write(root/'result.json',result);return result
    except BaseException:
        write(root/'failure.json',dict(identity=identity,error=traceback.format_exc()));raise
    finally:env.close()


def recovery_interface(c,label,side):
    from rm_rl.goal_contract7.env import RecoveryEnv
    env=RecoveryEnv(c,'near');policy=controller(c,label)
    try:
        row=env.reset(14691000,side)
        for _ in range(4):
            goal=policy.predict(env,row)
            assert policy.mode=='recovery' and np.isfinite(goal).all()
            row=env.step(goal)
        return dict(label=label,side=side,mode=policy.mode,passed=True,native_decisions=4)
    finally:env.close()


def report(rows):
    summary=aggregate(rows)
    for label,s in summary.items():
        rs=[r for r in rows if r['policy']==label]
        s['draws']=sum(r['metrics'].get('winner') is None for r in rs)
        s['normal_weak_needs']=s['normal_weak_restored']=0
        from rm_rl.specialist7.quality import normal_recovery
        for r in rs:
            n,v=normal_recovery(r['metrics']['life_weak_events']);s['normal_weak_needs']+=n;s['normal_weak_restored']+=v
    return summary


def event(root,**fields):
    row=dict(time=time.time(),**fields);write(root/'progress.json',row)
    with (root/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);a=parser.parse_args()
    c=json.loads(Path(a.config).read_text());root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    _,hashes=parent_fingerprint(c)
    hashes.update({str(p.resolve()):digest(p) for p in Path(__file__).parent.glob('*.py')})
    hashes[str(Path(a.config).resolve())]=digest(a.config);hashes[c['candidate_recovery']]=digest(c['candidate_recovery'])
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    if (root/'manifest.json').exists():
        if json.loads((root/'manifest.json').read_text())['signature']!=signature:raise ValueError('Changed pilot cannot resume')
    else:
        write(root/'manifest.json',dict(signature=signature,hashes=hashes))
        for package in ('fullmatch_pilot7','goal_contract7'):
            shutil.copytree(ROOT/'rm_rl'/package,root/'source'/package,ignore=shutil.ignore_patterns('__pycache__'))
    write(root/'resolved_config.json',c);write(root/'RUNNING',dict(pid=os.getpid(),purpose='full_match_development_pilot'))
    conditions=c['conditions'];systems=c['systems'];total=len(conditions)*len(systems)
    assert total==30 and total<=c['full_match_budget']
    write(root/'plan.json',dict(conditions=conditions,systems=systems,labels=LABELS,total=total,full_duration_s=420,
        kind='exploratory_development',prior_failed_conditions_reused=True,independent_final_test=False,
        near_only_candidate=True,user_requested_full_probe=True,automatic_promotion=False,old50_resumed=False))
    rows=[]
    try:
        event(root,status='preflight',completed=0,total=total)
        with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
            short=[pool.submit(one,c,conditions[0],label,signature,3,True) for label in systems]
            interfaces=[pool.submit(recovery_interface,c,label,side) for label in ('execution','new_recovery') for side in ('red','blue')]
            checked=[f.result() for f in short];interfaces=[f.result() for f in interfaces]
        write(root/'preflight.json',dict(passed=True,short_games=len(checked),short_decisions=sum(r['metrics']['duration_s'] for r in checked),recovery_interfaces=interfaces))
        event(root,status='full_match_running',completed=0,total=total)
        with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
            # Each wave contains paired policies, so early progress remains readable.
            fs={pool.submit(one,c,job,label,signature):(job,label) for job in conditions for label in systems}
            for f in as_completed(fs):
                rows.append(f.result());write(root/'results.json',rows);write(root/'summary_partial.json',report(rows))
                event(root,status='full_match_running',completed=len(rows),total=total,last=dict(job=rows[-1]['job'],label=rows[-1]['policy'],win=rows[-1]['metrics']['win']))
        verify(c);summary=report(rows);write(root/'summary.json',summary)
        write(root/'complete.json',dict(n=len(rows),summary=summary,exploratory_only=True,promoted=False))
        event(root,status='complete',completed=len(rows),total=total,summary=summary)
    except BaseException:
        write(root/'failure.json',dict(error=traceback.format_exc()));event(root,status='failed',error=traceback.format_exc());raise
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
