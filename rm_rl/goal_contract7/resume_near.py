"""Continue verified GPU BC without resampling/retraining after scheduler repair."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback
import torch
from rm_rl.continuous_tasks.common import ROOT,write,digest
from .common import fingerprint,event
from .training import ppo,load_data


def main():
    source_root=ROOT/'rm_runs/radar27_goal_contract7_aggressive_v2'
    root=ROOT/'rm_runs/radar27_goal_contract7_near_ppo_resume1';root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available(),'GPU required'
    stage=source_root/'recovery/stages/near';source=str(stage/'bc/best.pt')
    bc=json.loads((stage/'bc/complete.json').read_text());regression=json.loads((stage/'bc/retention/gate.json').read_text())
    assert bc['qualified'] and regression['passed']
    rows=json.loads((stage/'demonstrations/selected.json').read_text());data=load_data(rows)
    c=json.loads((source_root/'resolved_config.json').read_text())
    c.update(campaign_root=str(root),output=str(root/'recovery'),kind='recovery',initial_checkpoint=source,
        train_courses=['near'],eval_courses=['near'],ppo_steps=16384,critic_warmup_steps=2048,
        continuation_of=str(source_root),continuation_reason='Repair single-course worker indexing; reuse exact qualified BC and86 demonstrations')
    _,hashes=fingerprint(c);hashes[source]=digest(source)
    hashes.update({r['data_file']:r['data_sha256'] for r in rows})
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    if (root/'manifest.json').exists():
        if json.loads((root/'manifest.json').read_text())['signature']!=signature:raise ValueError('Changed continuation')
    else:
        write(root/'manifest.json',dict(signature=signature,hashes=hashes))
        shutil.copytree(ROOT/'rm_rl/goal_contract7',root/'source'/'goal_contract7',ignore=shutil.ignore_patterns('__pycache__'))
    write(root/'resolved_config.json',c);write(root/'RUNNING',dict(pid=os.getpid(),device=torch.cuda.get_device_name()))
    write(root/'branch_entry_gates.json',dict(recovery=dict(physical_successes=6,physical_total=6,status='qualified_for_independent_training'),
        chase=dict(status='stopped_at_physical_gate',physical_successes=6,physical_total=6)))
    log=lambda **fields:event(root/'recovery',branch='recovery',**fields)
    event(root,status='campaign_started',device=torch.cuda.get_device_name(),continuation_of=str(source_root),retrained_bc=False)
    try:
        result=ppo(c,data,source,root/'recovery'/'ppo',signature,bc['gate']['report'],log)
        result.update(scope='near_only',mid_far_qualified=False,promoted=False)
        write(root/'complete.json',result);event(root,status='campaign_complete',result=result)
    except BaseException:
        write(root/'failure.json',dict(error=traceback.format_exc()));event(root,status='campaign_failed',error=traceback.format_exc());raise
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
