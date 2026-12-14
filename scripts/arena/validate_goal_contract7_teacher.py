import argparse
import json
from pathlib import Path
from rm_rl.goal_contract7.evaluate import evaluate,jobs
from rm_rl.goal_contract7.common import event


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--kind',choices=['chase','recovery'],required=True)
    a=p.parse_args();c=json.loads(Path(a.config).read_text());c['kind']=a.kind
    out=Path(c['output'])/a.kind/'teacher_development';out.mkdir(parents=True,exist_ok=True)
    print(evaluate(c,jobs(c),out,None,lambda **fields:event(out,**fields)),flush=True)
