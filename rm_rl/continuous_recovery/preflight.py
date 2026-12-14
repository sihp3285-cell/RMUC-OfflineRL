"""Real-physics positive controls; never part of reported policy performance."""
import argparse
import json
from pathlib import Path
from rm_rl.continuous_tasks.common import ROOT,write,digest
from .evaluate import evaluate


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    c=json.loads((ROOT/'configs/radar/continuous_recovery7_v1.json').read_text())
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    c.update(eval_workers=2)
    reports={}
    for stage in ('near','far','pressure'):
        reports[stage]=evaluate(c,stage,None,'positive_control',out/stage,'preflight-recovery7',small=True)
        print(stage,json.dumps(reports[stage]),flush=True)
    valid=all(r['recovery_rate']==1 and r['effective_invalid']==0 and (s=='near' or r['rejoin_rate']==1) for s,r in reports.items())
    write(out/'receipt.json',dict(passed=valid,reports=reports,source_sha256=digest(c['source']),
                                 note='Six mechanism checks, not trained policy results.'))
    if not valid:raise RuntimeError('Recovery mechanism positive control failed')


if __name__=='__main__':main()
