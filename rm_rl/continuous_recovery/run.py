"""Independent bounded branches, frozen manifests, pause/resume, final holdout."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from rm_rl.continuous_tasks.common import ROOT,write,digest,fingerprint
from .evaluate import evaluate,passed
from .train import branch


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/radar/continuous_recovery7_v1.json')
    p.add_argument('--out');p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--preflight-stop-after',type=int);a=p.parse_args()
    if a.preflight_stop_after is not None and not a.smoke:raise ValueError('Preflight yield is smoke-only')
    c=json.loads((ROOT/a.config).read_text())
    if digest(c['source'])!=c['source_sha256']:raise ValueError('Original source checkpoint hash differs')
    if a.smoke:
        c.update(workers=2,eval_workers=2,rollout=8,sequence=8,burn_in=4,ppo_epochs=1,validate_every=64,
                 recovery_horizon_s=8,horizon_s=8,patience=10)
        c['branches']=[dict(name='smoke_recovery',kind='recovery',seed=20261110,offset=700000,steps=128)]
    out=Path(a.out or c['output']).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (out/'manifest.json').exists() and not a.resume:raise ValueError('Output exists; use --resume or a new directory')
    if (out/'PAUSE').exists():raise RuntimeError('PAUSE marker present; remove only after an explicit resume request')
    base_sig,hashes=fingerprint(c)
    paths=list((ROOT/'rm_rl/continuous_recovery').glob('*.py'))+[ROOT/'scripts/arena/range_gate.py',ROOT/'scripts/arena/diagnose_chase7.py',ROOT/'scripts/arena/quick_moving_combat.py',ROOT/'configs/radar/continuous_recovery7_v1.json']
    hashes.update({str(path):digest(path) for path in paths})
    manifest=dict(schema=c['schema'],config=c,hashes=hashes,smoke=a.smoke,training_budget=sum(b['steps'] for b in c['branches']),
                  actor_contract='334 protocol/history inputs plus 24 internally derived public-polygon features; no truth/task ID.',
                  execution_contract='Both exercise ground robots capped at 7 m; aircraft excluded; native ballistics unchanged.',
                  diagnostic='rm_runs/radar27_chase7_diagnosis_v1',no_automatic_deployment=True)
    signature=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest();manifest['fingerprint']=signature
    if a.resume:
        if json.loads((out/'manifest.json').read_text())['fingerprint']!=signature:raise ValueError('Resume fingerprint differs')
    else:
        write(out/'manifest.json',manifest);write(out/'config.json',c)
        for path in paths:
            target=out/'source'/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    write(out/'RUNNING',dict(pid=os.getpid(),fingerprint=signature,started=time.time()))
    def log(**row):
        record={'time':time.time(),**row};write(out/'progress.json',record)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')
        print(json.dumps(record,allow_nan=False),flush=True)
    try:
        baselines={}
        for stage in ('chase','near','far','pressure'):
            path=out/'baseline'/stage/'summary.json'
            if path.exists():baselines[stage]=json.loads(path.read_text())
            else:
                log(status='baseline_validation',stage=stage)
                baselines[stage]=evaluate(c,stage,None,'original',path.parent,signature,small=a.smoke)
        results=[]
        for spec in c['branches']:
            result=branch(c,spec,out,signature,log,baselines,smoke=a.smoke,preflight_stop_after=a.preflight_stop_after);results.append(result)
            if result['status'] in ('paused','preflight_yield'):log(status=result['status']);return
        write(out/'branches.json',results)
        assert digest(c['source'])==hashes[c['source']]
        if not a.smoke:
            candidates=[r for r in results if r['branch']['kind']=='recovery' and r['best'] is not None]
            chosen=max(candidates,key=lambda r:tuple(r['best']['rank'])) if candidates else None
            comparisons={}
            if chosen:
                shutil.copy2(chosen['checkpoint'],out/'selected_diagnostic.pt')
                write(out/'selection.json',dict(branch=chosen['branch']['name'],checkpoint=chosen['checkpoint'],development=chosen['best'],
                                               diagnostic_only=True,selection_uses_test=False))
                for stage in ('near','far','pressure','chase'):
                    comparisons[stage]={}
                    for mode,cp in [('original',None),('composite',str(out/'selected_diagnostic.pt'))]:
                        log(status='holdout_evaluation',stage=stage,policy=mode)
                        comparisons[stage][mode]=evaluate(c,stage,cp,mode,out/'holdout'/stage/mode,signature,test=True)
                gate=all(passed(comparisons[s]['composite'],s,c) for s in ('near','far','pressure'))
                cb,ob=comparisons['chase']['composite'],comparisons['chase']['original']
                gate=gate and cb['kills']>=ob['kills'] and cb['damage']>=.9*ob['damage'] and cb['own_deaths']<=ob['own_deaths']
                write(out/'comparison.json',dict(stages=comparisons,quality_gate_passed=bool(gate),deployment_qualified=False,
                                                note='48 episodes per policy = 96 total, with 24 independent red/blue layout pairs. No complete-match qualification.'))
        log(status='complete',sampled_steps=sum(r['steps'] for r in results),budget=manifest['training_budget'],source_unchanged=True,
            note='All bounded branches and holdout checks finished; original remains unchanged.')
    except BaseException as exc:
        log(status='failed',error=repr(exc));raise
    finally:(out/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
