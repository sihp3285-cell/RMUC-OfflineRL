"""Audited continuation: preserve optimizer/RNG/counters and reserve lost samples."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import traceback
import numpy as np
import torch
from rm_rl.continuous_tasks.common import ROOT,write,digest
from .common import fingerprint,event
from .training import ppo,load_data,require_gpu


def equal_tree(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.cpu(),b.cpu())
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal_tree(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):return type(a)==type(b) and len(a)==len(b) and all(equal_tree(x,y) for x,y in zip(a,b))
    return a==b


def main():
    p=argparse.ArgumentParser();p.add_argument('--from-run',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();old=Path(a.from_run).resolve();root=Path(a.output).resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);require_gpu()
    parent_checkpoint=old/'recovery/ppo/last.pt';state=torch.load(parent_checkpoint,map_location='cpu',weights_only=False)
    parent_manifest=json.loads((old/'manifest.json').read_text())
    assert state['fingerprint']==parent_manifest['signature']
    original_c=json.loads((old/'resolved_config.json').read_text());source=state['source']
    origin=ROOT/'rm_runs/radar27_goal_contract7_aggressive_v2/recovery/stages/near'
    bc=json.loads((origin/'bc/complete.json').read_text());regression=json.loads((origin/'bc/retention/gate.json').read_text())
    assert bc['qualified'] and regression['passed'] and source==bc['checkpoint']
    baseline=torch.load(source,map_location='cpu',weights_only=False)
    if state['actor_updates']==0:
        assert all(torch.equal(v,baseline['state_dict'][k]) for k,v in state['state_dict'].items() if not k.startswith('critic.'))
    rows=json.loads((origin/'demonstrations/selected.json').read_text());data=load_data(rows)
    native=ROOT/'rm_runs/radar27_goal_contract7_preparation_fix_v1/native_receipt.json'
    closed=ROOT/'rm_runs/radar27_goal_contract7_preparation_fix_v1/closed_loop_receipt.json'
    assert json.loads(native.read_text())['passed'] and json.loads(closed.read_text())['passed']
    gpu_receipt=ROOT/'rm_runs/radar27_goal_contract7_gpu_mode_regression_v1/receipt.json'
    gpu_check=json.loads(gpu_receipt.read_text())
    assert gpu_check['passed'] and gpu_check['ppo_actor_changed'] and gpu_check['ppo_recurrent_weights_changed']
    assert gpu_check['training_source_sha256']==digest(Path(__file__).with_name('training.py'))
    # The interrupted rollout was not committed. Charge its entire maximum size
    # against the original budget, even though only part may have been collected.
    reserve=original_c['rollout']*original_c['workers']
    reserved=original_c.get('discarded_rollout_reserved_decisions',0)+reserve
    total_cap=original_c['ppo_steps']+original_c.get('discarded_rollout_reserved_decisions',0)
    c={**original_c,'campaign_root':str(root),'output':str(root/'recovery'),'continuation_of':str(old),
        'ppo_steps':original_c['ppo_steps']-reserve,'discarded_rollout_reserved_decisions':reserved,
        'continuation_reason':'Native projectile settling in injury preparation; checkpoint state retained exactly'}
    assert c['ppo_steps']>state['steps']
    _,hashes=fingerprint(c)
    hashes.update({str(parent_checkpoint):digest(parent_checkpoint),str(Path(source)):digest(source),str(native):digest(native),str(closed):digest(closed)})
    hashes[str(gpu_receipt)]=digest(gpu_receipt)
    hashes.update({r['data_file']:r['data_sha256'] for r in rows})
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    out=root/'recovery/ppo';out.mkdir(parents=True,exist_ok=True)
    if (root/'manifest.json').exists():
        assert json.loads((root/'manifest.json').read_text())['signature']==signature,'Changed continuation'
    else:
        write(root/'manifest.json',dict(signature=signature,hashes=hashes))
        shutil.copytree(ROOT/'rm_rl/goal_contract7',root/'source/goal_contract7',ignore=shutil.ignore_patterns('__pycache__'))
    if not (out/'last.pt').exists():
        migrated=dict(state,fingerprint=signature,config=c,continuation_parent_sha256=digest(parent_checkpoint))
        temp=out/'last.tmp';torch.save(migrated,temp);temp.replace(out/'last.pt')
        restored=torch.load(out/'last.pt',map_location='cpu',weights_only=False)
        checks={k:equal_tree(state[k],restored[k]) for k in ('state_dict','optimizer','steps','updates','actor_updates','counts','python_rng','numpy_rng','torch_rng','cuda_rng')}
        assert all(checks.values())
        write(root/'checkpoint_transfer.json',dict(parent=str(parent_checkpoint),parent_sha256=digest(parent_checkpoint),unchanged=checks))
    write(root/'resolved_config.json',c)
    write(root/'budget.json',dict(saved_decisions=state['steps'],discarded_rollout_upper_bound=reserve,
        cumulative_discarded_reserve=reserved,optimized_decision_cap=c['ppo_steps'],total_decision_cap=total_cap))
    write(root/'branch_entry_gates.json',dict(recovery=dict(status='qualified_for_independent_training',physical_successes=6,physical_total=6),
        chase=dict(status='stopped_at_physical_gate',physical_successes=6,physical_total=6)))
    write(root/'RUNNING',dict(pid=os.getpid(),device=torch.cuda.get_device_name()))
    log=lambda **fields:event(root/'recovery',branch='recovery',**fields)
    event(root,status='campaign_started',continuation_of=str(old),device=torch.cuda.get_device_name())
    log(status='ppo_sampling',steps=state['steps'],budget=c['ppo_steps'],updates=state['updates'],actor_updates=state['actor_updates'],course='near',device='cuda')
    try:
        teacher=json.loads((origin/'teacher/summary.json').read_text())
        result=ppo(c,data,source,out,signature,teacher,log)
        result.update(scope='near_only',mid_far_qualified=False,promoted=False,discarded_rollout_reserved_decisions=reserved)
        write(root/'complete.json',result);event(root,status='campaign_complete',result=result)
    except BaseException:
        write(root/'failure.json',dict(error=traceback.format_exc()));event(root,status='campaign_failed',error=traceback.format_exc());raise
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
