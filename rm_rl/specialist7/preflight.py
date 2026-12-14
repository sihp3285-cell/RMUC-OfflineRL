"""Native mechanism controls and ordered/parallel reproducibility gates."""
import argparse
import gzip
import hashlib
import inspect
import json
from pathlib import Path
import time

from .runtime import ROOT, setup
from .evaluate import skill_evaluate,full_evaluate
from rm_rl.continuous_tasks.common import write


def mechanism(c,out):
    reports={}
    for stage in ('near','far','pressure'):
        reports[stage]=skill_evaluate(c,stage,None,Path(out)/stage,'native-positive-v1',mode='positive',small=True)
        print(stage,json.dumps(reports[stage]),flush=True)
    passed=all(r['recovery_rate']==1. and (stage=='near' or r['rejoin_rate']==1.) for stage,r in reports.items())
    write(Path(out)/'receipt.json',dict(passed=passed,reports=reports,policy_performance=False,total=6))
    if not passed:raise RuntimeError('Native recovery positive control failed')
    return reports


def cache_gate(c,out):
    setup(c)
    import sdk
    from rmuc_arena.engine import arena_map
    sdk._NAV_GRAPHS.clear();graph=sdk._prepare_chapter4(arena_map('rmuc2027'),'red',False)
    height=inspect.getclosurevars(graph[2]).nonlocals['height']
    p=(10.972639634350264,4.059233433406596);q=(10.977560365649738,4.062666566593404)
    a=[height(*p),height(*q)];b=[height(*q),height(*p)]
    if abs(a[0]-a[1])<.25 or a!=b[::-1]:raise AssertionError('Height cache is still order dependent')
    jobs=[dict(opponent=op,seed=c['dev_seed_start']+i,side=side) for i,(op,side) in enumerate([
        ('opus_assault','red'),('trident','blue'),('gemini38_2027_hunter','red'),('step5_2027_echo','blue')])]
    systems={'chase':{},'v3':{},'original_recovery':{}}
    full_evaluate(c,systems,Path(out)/'a','cache-repro-a',horizon=60,jobs=jobs)
    local=dict(c,eval_workers=3)
    full_evaluate(local,dict(reversed(list(systems.items()))),Path(out)/'b','cache-repro-b',horizon=60,jobs=list(reversed(jobs)))
    differences=[]
    for path in (Path(out)/'a').glob('*/*/trace.jsonl.gz'):
        other=Path(out)/'b'/path.relative_to(Path(out)/'a')
        with gzip.open(path,'rt') as f:one=[json.loads(x) for x in f]
        with gzip.open(other,'rt') as f:two=[json.loads(x) for x in f]
        if one!=two:differences.append(str(path.relative_to(Path(out)/'a')))
    receipt=dict(passed=not differences,repetitions=24,horizon_s=60,height_pq=a,different_trajectories=differences,
                 rule='Same systems/seeds with reordered jobs and different parallelism must reproduce exact trajectories.')
    write(Path(out)/'receipt.json',receipt)
    if differences:raise RuntimeError('Cache isolation reproducibility gate failed: '+repr(differences))
    return receipt


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/radar/specialists7_v1.json');p.add_argument('--out',required=True)
    p.add_argument('--phase',choices=['mechanism','cache'],required=True);a=p.parse_args()
    c=json.loads((ROOT/a.config).read_text());root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
    if a.phase=='mechanism':mechanism(c,root)
    else:cache_gate(c,root)


if __name__=='__main__':main()
