"""Actual PPO interruption/resume audit; never qualified as training results."""
import argparse
import json
from pathlib import Path
import torch
from .runtime import ROOT,fingerprint
from .train import branch
from rm_rl.continuous_tasks.common import write,digest


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    c=json.loads((ROOT/'configs/radar/specialists7_v1.json').read_text())
    c.update(workers=2,rollout=8,sequence=8,burn_in=4,ppo_epochs=1,validate_every=128)
    spec=dict(name='smoke',kind='recovery',seed=20261112,offset=700000,steps=128)
    out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True);sig,hashes=fingerprint(c);original=digest(c['chase'])
    def log(**row):print(json.dumps(row,allow_nan=False),flush=True)
    first=branch(c,spec,out/'branch',sig,log,smoke=True,stop_after=64)
    if first.get('status')!='smoke_yield':raise AssertionError('Missing actual interruption')
    before=torch.load(out/'branch/last.pt',map_location='cpu',weights_only=False)
    try:branch(c,spec,out/'branch',sig+'-changed',log,smoke=True)
    except ValueError:rejected=True
    else:raise AssertionError('Changed-fingerprint resume was accepted')
    final=branch(c,spec,out/'branch',sig,log,smoke=True)
    after=torch.load(out/'branch/last.pt',map_location='cpu',weights_only=False)
    changed={prefix:sum(not torch.equal(v,after['state_dict'][k]) for k,v in before['state_dict'].items() if k.startswith(prefix)) for prefix in ('actor.','rnn.','encoder.','semantic.','critic.')}
    if not all(changed.values()) or after['steps']!=128 or original!=digest(c['chase']):raise AssertionError('Resume did not train actual experts safely')
    write(out/'receipt.json',dict(passed=True,interrupted_steps=64,resumed_steps=128,changed_tensors=changed,frozen_chase_unchanged=True,
                                 changed_fingerprint_resume_rejected=rejected,formal_training_samples=0,fingerprint=sig))


if __name__=='__main__':main()
