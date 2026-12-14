import gzip
import json
import math
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from pathlib import Path
import random
import numpy as np
import torch
from rm_rl.continuous_recovery.model import load
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_tasks.common import write,digest
from rm_rl.specialist7.chase import ChaseEnv
from rm_rl.specialist7.policy import Controller
from rm_rl.specialist7.evaluate import chase_pass
from .boundary import install
from .env import RecoveryEnv,Teacher
from rm_rl.continuous.env import sentry
from rm_rl.waypoint.radar import canonical_xy


def motion(trace):
    ps=np.asarray([trace[0]['before_position']]+[r['position'] for r in trace]);ds=np.diff(ps,axis=0)
    lengths=np.linalg.norm(ds,axis=1) if len(ds) else np.array([])
    reversals=sum(np.dot(a,b)<-.5*np.linalg.norm(a)*np.linalg.norm(b) for a,b in zip(ds[:-1],ds[1:]) if min(np.linalg.norm(a),np.linalg.norm(b))>.25)
    idle=sum(math.dist(t['position'],t['goal'])>1. and np.linalg.norm(d)<.1 for t,d in zip(trace,ds) if t.get('goal') is not None)
    goals=[np.array(t['goal']) for t in trace if t.get('goal') is not None]
    return dict(path_m=float(lengths.sum()),reversals=int(reversals),stuck_decisions=int(idle),
                goal_switches=int(sum(np.linalg.norm(a-b)>.5 for a,b in zip(goals[:-1],goals[1:]))))


def one(c,job,out,checkpoint=None):
    torch.set_num_threads(1);random.seed(job['seed']);np.random.seed(job['seed']);torch.manual_seed(0)
    root=Path(out);root.mkdir(parents=True,exist_ok=True);key=f"{job['course']}-{job['seed']}-{job['side']}"
    path=root/(key+'.json')
    if path.exists():
        r=json.loads(path.read_text())
        if r['checkpoint_sha256']!=(digest(checkpoint) if checkpoint else None):raise ValueError('Cached policy changed')
        if r['execution']!=c['execution'] or digest(root/(key+'.jsonl.gz'))!=r['trace_sha256']:raise ValueError('Cached exercise changed')
        return r
    chase=job['course']=='chase';env=ChaseEnv(c) if chase else RecoveryEnv(c,job['course'])
    controller=Controller(c,'candidate' if checkpoint else 'chase',recovery=checkpoint) if chase else None
    if chase and checkpoint:
        from rm_rl.continuous_recovery.control import RecoveryLatch
        controller.recovery=RecoveryLatch(**c['recovery_latch'],return_polygons=[])
    model=load(checkpoint)[0] if checkpoint and not chase else None;hidden=torch.zeros(1,c['hidden'])
    try:
        row=env.reset(job['seed'],job['side'])
        if chase:install(env,c);row=env.observation()
        teacher=Teacher(env.guard.arena,env.guard);trace=[]
        while True:
            own=sentry(env.frame,env.side);before=list(canonical_xy(own['x'],own['y'],env.side))
            if chase:goal=controller.predict(env,row)
            elif model is None:goal=teacher.predict(row['obs'])
            elif not row['decision_active']:hidden.zero_();goal=np.zeros(2,np.float32)
            else:
                if row['rnn_reset']:hidden.zero_()
                with torch.no_grad():dist,_,hidden=model(torch.from_numpy(row['obs'])[None,None],hidden)
                goal=decode(dist.mean[0,0].numpy(),row['obs'])
            row=env.step(goal,trace=True);t=row['trace'];t.update(raw_goal=goal.tolist(),before_position=before);trace.append(t)
            if row['done']:break
        with gzip.open(root/(key+'.jsonl.gz'),'wt',compresslevel=1) as f:
            for t in trace:f.write(json.dumps(t,allow_nan=False)+'\n')
        result=dict(job=job,execution=c['execution'],metrics=row['episode'],motion=motion(trace),
                    checkpoint_sha256=digest(checkpoint) if checkpoint else None,trace_sha256=digest(root/(key+'.jsonl.gz')))
        write(path,result);return result
    finally:env.close()


def evaluate(c,jobs,out,checkpoint=None,log=None):
    root=Path(out);root.mkdir(parents=True,exist_ok=True);rows=[]
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,c,j,str(root),checkpoint) for j in jobs]
        for future in as_completed(futures):
            rows.append(future.result());write(root/'results.json',rows)
            write(root/'progress.json',dict(completed=len(rows),total=len(jobs)))
            if log:log(status='evaluating',folder=str(root),completed=len(rows),total=len(jobs))
    ms=[r['metrics'] for r in rows]
    m=dict(n=len(rows),motion={k:sum(r['motion'][k] for r in rows) for k in rows[0]['motion']})
    if jobs[0]['course']=='chase':
        m.update(kills=sum(r['kill_success'] for r in ms),deaths=sum(r['own_death'] for r in ms),
                 damage_per_alive_min=float(np.mean([r['damage_dealt_per_alive_min'] for r in ms])))
    else:
        m.update(recovered=sum(r['recovered'] for r in ms),entered=sum(r['entered_supply'] for r in ms),
                 recovery_rate=sum(r['recovered'] for r in ms)/len(ms),deaths=sum(r['deaths'] for r in ms),
                 effective_invalid=max(r['effective_invalid'] for r in ms),
                 mean_duration_s=float(np.mean([r['duration_s'] for r in ms])))
        m['courses']={course:dict(n=sum(r['job']['course']==course for r in rows),
                          recovery_rate=float(np.mean([r['metrics']['recovered'] for r in rows if r['job']['course']==course])))
                      for course in sorted({r['job']['course'] for r in rows})}
    write(root/'summary.json',m);return m


def recovery_jobs(c,test=False):
    start=c['test_seed_start'] if test else c['dev_seed_start']
    return [dict(seed=start+101*i,side=side,course=course) for course in ('edge','near') for i in range(10) for side in ('red','blue')]


def execution_gate(c,root,log):
    jobs=[dict(seed=c['dev_seed_start']+60000+101*i,side=s,course='chase') for i in range(6) for s in ('red','blue')]
    base=evaluate(dict(c,execution='original'),jobs,root/'original',log=log)
    candidate=evaluate(dict(c,execution='intent'),jobs,root/'intent',log=log)
    retained=chase_pass(candidate,base)
    improved=(candidate['motion']['reversals']<base['motion']['reversals'] or candidate['motion']['stuck_decisions']<base['motion']['stuck_decisions'])
    movement_ok=(candidate['motion']['reversals']<=base['motion']['reversals'] and candidate['motion']['stuck_decisions']<=base['motion']['stuck_decisions'])
    accepted=bool(retained and improved and movement_ok)
    result=dict(selected='intent' if accepted else 'original',candidate_accepted=accepted,chase_preserved=retained,
                motion_improved=bool(improved and movement_ok),original=base,intent=candidate,
                note='Same frozen chase weights. Execution-layer benefit is separate from learned recovery.')
    write(root/'decision.json',result);return result
