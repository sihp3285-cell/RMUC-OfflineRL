"""Bounded native qualification. A failed physical teacher blocks formal training."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import numpy as np
import torch
from rm_rl.continuous_tasks.common import write,digest
from .common import event
from .evaluate import one
from .model import migrate
from .task import Task
from .navigation import Planner


def equivalence(c,kind,side,seed):
    from rm_rl.specialist7.chase import ChaseEnv
    from rm_rl.recovery_bootstrap.env import RecoveryEnv,Teacher
    results=[]
    for logging in (False,True):
        env=ChaseEnv(c) if kind=='chase' else RecoveryEnv(c,'edge')
        try:
            row=env.reset(seed,side);task=Task(kind,Planner(env.guard,side),env.frame['time']) if logging else None
            teacher=Teacher(env.guard.arena,env.guard);rows=[]
            for _ in range(8):
                if task:task.update(row['obs'],env.frame['time']);task.audit()
                goal=teacher.predict(row['obs']) if kind=='recovery' else np.array([12.,7.5],np.float32)
                rows.append(row['obs'].tolist());row=env.step(goal,trace=True)
                rows.append(row['trace'])
                if row['done']:break
            results.append(hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest())
        finally:env.close()
    return dict(kind=kind,side=side,seed=seed,passed=results[0]==results[1],hashes=results)


def migration_smoke(c,root):
    from rm_rl.continuous_recovery.model import load as load_old
    from .model import save,load
    from .task import OBS_DIM
    assert torch.cuda.is_available(),'CUDA required; CPU fallback disabled'
    result=[]
    torch.set_num_threads(1);torch.manual_seed(20261116)
    for kind,source in [('chase',c['chase']),('recovery',c['current_recovery'])]:
        old,_=load_old(source);model,_=migrate(source)
        obs=torch.rand(3,2,334);extended=torch.cat([obs,torch.rand(3,2,32)],-1);h=torch.randn(2,c['hidden'])
        with torch.no_grad():a,_,_=old(obs,h);b,_,_=model(extended,h)
        error=float((a.mean-b.mean).abs().max());assert error<1e-6,error
        model=model.cuda();optimizer=torch.optim.Adam(model.parameters(),lr=1e-4)
        before={k:v.detach().clone() for k,v in model.named_parameters()}
        x=extended.cuda();dist,values,_=model(x,h.cuda(),torch.zeros(3,2,53,device='cuda'))
        loss=(dist.mean-.1).square().mean()+values.square().mean();optimizer.zero_grad();loss.backward();optimizer.step()
        changed=[k for k,v in model.named_parameters() if not torch.equal(before[k],v.detach())]
        assert changed and any(k.startswith('actor.') for k in changed)
        save(Path(root)/(kind+'-gpu-smoke.pt'),model,c,'preflight',steps=0,synthetic_updates=1,formal_training=False)
        restored,_=load(Path(root)/(kind+'-gpu-smoke.pt'))
        assert all(torch.equal(v.cpu(),restored.state_dict()[k]) for k,v in model.state_dict().items())
        result.append(dict(kind=kind,source_sha256=digest(source),migration_max_error=error,device=str(next(model.parameters()).device),
            changed_tensors=len(changed),synthetic_update=True,formal_training_decisions=0))
    return dict(device=torch.cuda.get_device_name(),branches=result)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--output',required=True)
    a=parser.parse_args();c=json.loads(Path(a.config).read_text());root=Path(a.output);root.mkdir(parents=True,exist_ok=True)
    log=lambda **kw:event(root,**kw)
    gpu=migration_smoke(c,root);write(root/'gpu.json',gpu);log(status='gpu_verified',device=gpu['device'])
    equiv=[];native=[]
    with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as pool:
        fs=[pool.submit(equivalence,{**c,'execution':'original'},kind,side,c['dev_seed_start']+90000)
            for kind in ('chase','recovery') for side in ('red','blue')]
        for f in as_completed(fs):
            equiv.append(f.result());write(root/'logging_equivalence.json',equiv);log(status='logging_equivalence',completed=len(equiv),passed=equiv[-1]['passed'])
        if not all(r['passed'] for r in equiv):raise RuntimeError('Passive logging changed original execution')
        conditions=[dict(kind=kind,course=course,seed=c['dev_seed_start']+91000+101*i,side=side)
            for kind,courses in [('recovery',('near','mid','far')),('chase',('retreat','turn','reacquire'))]
            for i,course in enumerate(courses) for side in ('red','blue')]
        fs={pool.submit(one,c,j,str(root/'positive_controls')):j for j in conditions}
        for f in as_completed(fs):
            try:r=f.result()
            except Exception as exc:r=dict(job=fs[f],success=False,error=repr(exc))
            native.append(r);write(root/'positive_controls.json',native)
            log(status='native_positive_control',completed=len(native),total=12,successful=sum(r['success'] for r in native),latest=native[-1]['job'])
    passed=all(r['success'] for r in native)
    receipt=dict(passed=passed,gpu=gpu,logging_trials=len(equiv),positive_controls=len(native),successful=sum(r['success'] for r in native),
        formal_training_started=False,next_stage='physical_execution_passed_needs_native_learning_smoke' if passed else 'diagnose_failed_physical_controls')
    write(root/'receipt.json',receipt);log(status='preflight_physics_passed' if passed else 'stopped_at_physical_gate',**receipt)


if __name__=='__main__':main()
