"""Matched native evaluation; staged full-game budget and independent skill gates."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import random
import time
import numpy as np
import torch

from .env import Env
from .tasks import RecoveryEnv
from .policy import Controller
from rm_rl.continuous_recovery.model import load
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_tasks.common import write,digest


def full_jobs(c,test=False):
    start=c['test_seed_start'] if test else c['dev_seed_start']
    return [dict(opponent=opponent,seed=start+5000+1010*k+i,side=side)
            for k,opponent in enumerate(c['opponents']) for i in range(2 if test else 1) for side in ('red','blue')]


def full_one(c,job,label,recovery,defense,out,signature,horizon=420):
    torch.set_num_threads(1);random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(0)
    folder=Path(out)/label/f"{job['opponent']}-{job['seed']}-{job['side']}";folder.mkdir(parents=True,exist_ok=True)
    result_path=folder/'result.json'
    if result_path.exists():
        result=json.loads(result_path.read_text())
        if result['fingerprint']!=signature:raise ValueError('Full evaluation fingerprint mismatch')
        if digest(folder/'trace.jsonl.gz')!=result['trace_sha256']:raise ValueError('Cached trace changed')
        return result
    local=dict(c)
    if label=='v3':local['hysteresis']=dict(deadband=0.,confirm_s=0.,min_hold_s=0.,cluster_radius=1.)
    env=Env(local);controller=Controller(c,label,recovery,defense);begin=time.monotonic()
    try:
        row=env.reset(job['seed'],job['side'],'full',family='full',opponent=job['opponent'],teammate=c['baseline'],horizon=horizon)
        env.keep_native_trace=True
        with gzip.open(folder/'trace.jsonl.gz.tmp','wt',compresslevel=1) as handle:
            while True:
                row=env.step(controller.predict(env,row),trace=True)
                row['trace']['mode']=controller.mode
                handle.write(json.dumps(row['trace'],allow_nan=False)+'\n')
                if row['done']:break
        if horizon==420 and not row['episode']['finished']:raise AssertionError('Truncated full match')
        (folder/'trace.jsonl.gz.tmp').replace(folder/'trace.jsonl.gz')
        result=dict(job=job,policy=label,metrics=row['episode'],mode_switches=controller.switches,
                    fingerprint=signature,trace_sha256=digest(folder/'trace.jsonl.gz'),wall_s=time.monotonic()-begin)
        write(result_path,result);return result
    finally:env.close()


def aggregate(rows):
    out={}
    for label in sorted({r['policy'] for r in rows}):
        ms=[r['metrics'] for r in rows if r['policy']==label];hp=[e for m in ms for e in m['recovery_events'] if e['hp']]
        out[label]=dict(n=len(ms),wins=sum(m['win'] for m in ms),hp_needs=len(hp),hp_recovered=sum(e['recovered'] is not None for e in hp),
                        **{key:float(np.mean([m.get(key,0.) for m in ms])) for key in ('damage_dealt','damage_dealt_per_alive_min','deaths','enemy_control_fraction','own_full_fraction','unresolved')})
    return out


def full_evaluate(c,systems,out,signature,test=False,horizon=420,jobs=None,log=None):
    from .runtime import verify_manifest
    verify_manifest(c)
    root=Path(out);root.mkdir(parents=True,exist_ok=True);jobs=jobs or full_jobs(c,test)
    plan=dict(signature=signature,jobs=jobs,systems={label:{k:(digest(v) if v else None) for k,v in spec.items()} for label,spec in systems.items()},horizon=horizon)
    manifest=root/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=plan:raise ValueError('Full evaluation plan changed')
    write(manifest,plan);rows=[];total=len(jobs)*len(systems)
    write(root/'progress.json',dict(status='running',completed=0,total=total))
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(full_one,c,job,label,spec.get('recovery'),spec.get('defense'),str(root),signature,horizon) for job in jobs for label,spec in systems.items()]
        for future in as_completed(futures):
            rows.append(future.result());write(root/'results.json',rows)
            write(root/'progress.json',dict(status='running',completed=len(rows),total=total))
            if log:log(status='full_evaluation',completed=len(rows),total=total,folder=str(root))
    report=aggregate(rows);write(root/'summary.json',report);write(root/'progress.json',dict(status='complete',completed=total,total=total))
    return report


def skill_one(c,stage,seed,side,checkpoint,mode,out,signature):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(0)
    path=Path(out)/f'{stage}-{seed}-{side}.json'
    if path.exists():
        r=json.loads(path.read_text())
        if r['fingerprint']!=signature:raise ValueError('Skill cache changed')
        return r
    from .defense import DefenseEnv
    env=DefenseEnv(c) if stage=='defense' else RecoveryEnv(c,stage)
    model=load(checkpoint)[0] if checkpoint else None;h=torch.zeros(1,c['hidden'])
    try:
        row=env.reset(seed,side)
        while True:
            if mode=='positive':goal=env.positive_goal()
            elif not row['decision_active']:h.zero_();goal=np.zeros(2,np.float32)
            else:
                if row['rnn_reset']:h.zero_()
                with torch.no_grad():d,_,h=model(torch.from_numpy(row['obs'])[None,None],h)
                goal=decode(d.mean[0,0].numpy(),row['obs'])
            row=env.step(goal)
            if row['done']:break
        result=dict(stage=stage,seed=seed,side=side,metrics=row['episode'],fingerprint=signature)
        write(path,result);return result
    finally:env.close()


def skill_evaluate(c,stage,checkpoint,out,signature,mode='policy',small=False):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(json.dumps(dict(parent=signature,stage=stage,checkpoint=digest(checkpoint) if checkpoint else None,mode=mode,small=small),sort_keys=True).encode()).hexdigest()
    start=c['dev_seed_start']+10000*(('near','far','pressure','defense').index(stage)+1)
    jobs=[(start+101*i,side) for i in range(1 if small else 6) for side in ('red','blue')]
    rows=[]
    with ProcessPoolExecutor(max_workers=min(c['eval_workers'],len(jobs)),mp_context=mp.get_context('spawn')) as pool:
        fs=[pool.submit(skill_one,c,stage,seed,side,checkpoint,mode,str(root),signature) for seed,side in jobs]
        for future in as_completed(fs):rows.append(future.result());write(root/'results.json',rows)
    n=len(rows);ms=[r['metrics'] for r in rows]
    if stage=='defense':
        report=dict(n=n,defense_success_rate=sum(m['defense_success'] for m in ms)/n,
                    enemy_control_fraction=float(np.mean([m['enemy_control_fraction'] for m in ms])),
                    deaths=sum(m['deaths'] for m in ms),effective_invalid=max(m['effective_invalid'] for m in ms),
                    unresolved=float(np.mean([m['unresolved'] for m in ms])))
        write(root/'summary.json',report);return report
    report=dict(n=n,recovered=sum(m['recovered'] for m in ms),rejoined=sum(m['rejoined'] for m in ms),
                recovery_rate=sum(m['recovered'] for m in ms)/n,rejoin_rate=sum(m['rejoined'] for m in ms)/n,
                entered_supply=sum(m['entered_supply'] for m in ms),deaths=sum(m['deaths'] for m in ms),
                effective_invalid=max(m['effective_invalid'] for m in ms),unresolved=float(np.mean([m['unresolved'] for m in ms])))
    write(root/'summary.json',report);return report


def skill_pass(c,report,stage):
    return (report['recovery_rate']>=c['gates'][stage+'_recovery'] and report['effective_invalid']==0 and
            report['unresolved']<=c['gates']['max_unresolved'] and (stage=='near' or report['rejoin_rate']>=c['gates']['rejoin']))


def promotion(candidate,baseline):
    """Conjunctive gates. A failed candidate cannot win via a weighted score."""
    return dict(passed=bool(candidate['wins']>=baseline['chase']['wins'] and candidate['wins']>=baseline['v3']['wins'] and
        candidate['deaths']<=baseline['chase']['deaths'] and candidate['enemy_control_fraction']<=baseline['chase']['enemy_control_fraction'] and
        candidate['damage_dealt_per_alive_min']>=.95*baseline['chase']['damage_dealt_per_alive_min']),
        candidate=candidate,baseline=baseline,
        rule='Wins no lower than chase or V3; deaths/enemy control no worse than frozen chase; active-minute damage >=95% frozen chase.')


def chase_one(c,seed,side,recovery,defense,path,signature):
    from .chase import ChaseEnv
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(0)
    output=Path(path)/f'{seed}-{side}.json'
    if output.exists():
        row=json.loads(output.read_text())
        if row['fingerprint']!=signature:raise ValueError('Chase regression signature changed')
        return row
    env=ChaseEnv(c);policy=Controller(c,'candidate',recovery,defense)
    try:
        row=env.reset(seed,side)
        while True:
            row=env.step(policy.predict(env,row))
            if row['done']:break
        result=dict(seed=seed,side=side,metrics=row['episode'],fingerprint=signature);write(output,result);return result
    finally:env.close()


def chase_evaluate(c,out,signature,recovery=None,defense=None):
    root=Path(out);root.mkdir(parents=True,exist_ok=True)
    signature=hashlib.sha256(json.dumps(dict(parent=signature,recovery=digest(recovery) if recovery else None,defense=digest(defense) if defense else None),sort_keys=True).encode()).hexdigest()
    jobs=[(c['dev_seed_start']+60000+101*i,side) for i in range(6) for side in ('red','blue')]
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        rows=[f.result() for f in as_completed([pool.submit(chase_one,c,seed,side,recovery,defense,str(root),signature) for seed,side in jobs])]
    ms=[r['metrics'] for r in rows]
    report=dict(n=len(ms),kills=sum(m['kill_success'] for m in ms),deaths=sum(m['own_death'] for m in ms),
                damage_per_alive_min=float(np.mean([m['damage_dealt_per_alive_min'] for m in ms])))
    write(root/'results.json',rows);write(root/'summary.json',report);return report


def chase_pass(candidate,baseline):
    return candidate['kills']>=baseline['kills'] and candidate['deaths']<=baseline['deaths'] and candidate['damage_per_alive_min']>=.95*baseline['damage_per_alive_min']
