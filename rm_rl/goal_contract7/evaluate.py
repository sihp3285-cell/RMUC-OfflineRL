import gzip
import json
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from rm_rl.continuous_tasks.common import write,digest
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous.env import sentry
from rm_rl.waypoint.radar import canonical_xy
from rm_rl.recovery_bootstrap.evaluate import motion
from .env import make_env
from .model import load


def one(c,job,out,checkpoint=None,collect=False):
    torch.set_num_threads(1);root=Path(out);root.mkdir(parents=True,exist_ok=True)
    key=f"{job['course']}-{job['seed']}-{job['side']}";path=root/(key+'.json')
    identity=dict(checkpoint=digest(checkpoint) if checkpoint else None,job=job,collect=collect)
    if path.exists():
        result=json.loads(path.read_text())
        if result['identity']!=identity:raise ValueError('Cached evaluation identity changed')
        if digest(root/(key+'.jsonl.gz'))!=result['trace_sha256']:raise ValueError('Trace changed')
        if collect and digest(result['data_file'])!=result['data_sha256']:raise ValueError('Demonstration changed')
        return result
    env=make_env(c,job['kind'],job['course']);model=load(checkpoint)[0] if checkpoint else None
    hidden=torch.zeros(1,c['hidden']);trace=[];data={k:[] for k in ('obs','goal','latent','start','weight')}
    try:
        row=env.reset(job['seed'],job['side']);initial=row['obs'].copy()
        while True:
            obs=row['obs'];r=sentry(env.frame,env.side);before=list(canonical_xy(r['x'],r['y'],env.side))
            if model is None:goal=env.teacher_goal()
            elif not row['decision_active']:hidden.zero_();goal=np.zeros(2,np.float32)
            else:
                if row['rnn_reset']:hidden.zero_()
                with torch.no_grad():dist,_,hidden=model(torch.from_numpy(obs)[None,None],hidden)
                goal=decode(dist.mean[0,0].numpy(),obs)
            if collect:
                from .common import inverse_decode
                fields=dict(obs=obs,goal=goal,latent=inverse_decode(goal,obs),start=float(row['rnn_reset']),
                    weight=(2. if env.task.phase!='hold' else 1.)*float(row['decision_active']))
                for k,v in fields.items():data[k].append(v)
            row=env.step(goal,trace=True);row['trace'].update(before_position=before);trace.append(row['trace'])
            if row['done']:break
        with gzip.open(root/(key+'.jsonl.gz'),'wt',compresslevel=1) as f:
            for t in trace:f.write(json.dumps(t,allow_nan=False)+'\n')
        m=row['episode'];success=bool(m.get('recovered',False) if job['kind']=='recovery' else m.get('kill_success',False))
        success=success and not m.get('deaths',m.get('own_death',False))
        result=dict(identity=identity,job=job,metrics=m,success=success,motion=motion(trace),decisions=len(trace),
            trace_sha256=digest(root/(key+'.jsonl.gz')),actor_inputs='received334+public-derived32; no simulator truth')
        if collect:
            np.savez_compressed(root/(key+'.npz'),**{k:np.asarray(v,np.float32) for k,v in data.items()})
            result.update(data_file=str(root/(key+'.npz')),data_sha256=digest(root/(key+'.npz')))
        write(path,result);return result
    except Exception as exc:
        write(root/(key+'.failure.json'),dict(job=job,error=repr(exc),success=False))
        raise
    finally:env.close()


def jobs(c,test=False):
    start=c['test_seed_start'] if test else c['dev_seed_start']
    courses=c.get('eval_courses',('near','mid','far') if c['kind']=='recovery' else ('retreat','turn','reacquire'))
    return [dict(kind=c['kind'],seed=start+101*i,side=side,course=course)
        for course in courses for i in range(4) for side in ('red','blue')]


def evaluate(c,conditions,out,checkpoint=None,log=None):
    root=Path(out);root.mkdir(parents=True,exist_ok=True);rows=[]
    with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(one,c,j,str(root),checkpoint) for j in conditions]
        for future in as_completed(futures):
            rows.append(future.result());write(root/'results.json',rows)
            if log:log(status='evaluating',folder=str(root),completed=len(rows),total=len(conditions))
    result=dict(n=len(rows),successes=sum(r['success'] for r in rows),
        mean_duration_s=float(np.mean([r['metrics']['duration_s'] for r in rows])),
        deaths=sum(r['metrics'].get('deaths',r['metrics'].get('own_death',False)) for r in rows),
        motion={k:sum(r['motion'][k] for r in rows) for k in rows[0]['motion']},
        courses={k:dict(n=sum(r['job']['course']==k for r in rows),
            success_rate=float(np.mean([r['success'] for r in rows if r['job']['course']==k]))) for k in sorted({r['job']['course'] for r in rows})},
        effective_invalid=max(r['metrics'].get('effective_invalid',0) for r in rows),
        task_override_fraction=float(np.mean([r['metrics']['execution_counts'].get('task_override',0)/max(1,r['decisions']) for r in rows])))
    write(root/'summary.json',result);return result


def quality(report,teacher):
    reasons=[]
    for course,m in report['courses'].items():
        threshold=.8 if course=='far' else .9
        if m['success_rate']<threshold:reasons.append(course+' success below threshold')
    if report['deaths'] or report['effective_invalid']:reasons.append('Death or invalid endpoint')
    if report['mean_duration_s']>teacher['mean_duration_s']*2:reasons.append('Duration exceeds2x teacher')
    if report['motion']['path_m']>teacher['motion']['path_m']*2:reasons.append('Path exceeds2x teacher')
    if report['task_override_fraction']>teacher['task_override_fraction']+.20:reasons.append('Excessive task rescue; network benefit unproven')
    return dict(passed=not reasons,reasons=reasons,report=report)
