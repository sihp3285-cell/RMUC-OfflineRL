import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import time
from rm_rl.specialist7.runtime import ROOT,verify_manifest as verify_parent
from rm_rl.specialist7.evaluate import chase_pass
from rm_rl.waypoint.protocol27 import contract
from rm_rl.continuous_tasks.common import write,digest
from .common import fingerprint,verify,event
from .evaluate import evaluate,execution_gate,recovery_jobs
from .demonstrations import collect
from .training import load_data,bc,ppo,quality


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/radar/recovery_bootstrap_v1.json');p.add_argument('--resume',action='store_true');a=p.parse_args()
    config=ROOT/a.config;c=json.loads(config.read_text());root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipt=json.loads(Path(c['preflight_receipt']).read_text())
    if not receipt['passed']:raise RuntimeError('Pilot preflight did not pass')
    for path,sha in receipt['hashes'].items():
        if digest(path)!=sha:raise ValueError('Preflight-tested dependency changed: '+path)
    # All old dependencies remain protected, including previously completed work.
    parent=json.loads((ROOT/'configs/radar/specialists7_v2.json').read_text());verify_parent(parent)
    if digest(c['chase'])!=c['chase_sha256']:raise ValueError('Frozen chase changed')
    _,hashes=fingerprint(c);hashes[str(config)]=digest(config)
    for name in ('test_specialist7.py','test_recovery_bootstrap.py'):
        path=ROOT/'tests'/name;hashes[str(path)]=digest(path)
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    manifest=dict(config=c,hashes=hashes,fingerprint=signature,training_cap=c['ppo_steps'],full_match_cap=c['full_match_budget'],
                  demonstrations=c['demo_trajectories'],independent_networks=True,old_experiments_unchanged=True,
                  observation_semantics_unchanged=True,formal_radio_or_serial_bridge_implemented=False)
    if (root/'manifest.json').exists():
        if not a.resume or json.loads((root/'manifest.json').read_text())!=manifest:raise ValueError('Existing or changed pilot; cannot resume')
    else:
        write(root/'manifest.json',manifest);write(root/'input_contract.json',contract())
        for path,sha in hashes.items():
            source=Path(path)
            try:relative=source.relative_to(ROOT)
            except ValueError:relative=Path('external')/(sha[:12]+'-'+source.name)
            target=root/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
    if (root/'decision.json').exists():print((root/'decision.json').read_text());return
    write(root/'RUNNING',dict(pid=os.getpid(),started=time.time(),fingerprint=signature))
    def log(**fields):event(root,**fields)
    def finish(status,reason,**fields):
        verify(c);result=dict(status=status,promoted=False,reason=reason,frozen_chase_unchanged=True,**fields)
        write(root/'decision.json',result);log(status=status,reason=reason,**fields)
        text=['# 示范起步恢复试验','','状态：'+status,'','说明：'+reason,'','冻结追击未改；未自动替换模型。独立终测/远程受压能力与实车部署均不能由本轮推定。','','详细结果见decision.json及各阶段gate.json。']
        (root/'RESULT.md').write_text('\n'.join(text)+'\n')
    try:
        log(status='execution_preflight',note='24 paired frozen-chase episodes; no learning')
        if (root/'execution/decision.json').exists():execution=json.loads((root/'execution/decision.json').read_text())
        else:execution=execution_gate(c,root/'execution',log)
        c=dict(c,execution=execution['selected']);write(root/'resolved_config.json',c)
        log(status='execution_selected',execution=c['execution'],candidate_accepted=execution['candidate_accepted'])
        # Four native controls also check that the selected executor supports both courses.
        controls=[dict(seed=c['dev_seed_start']+90000,side=s,course=course) for course in ('edge','near') for s in ('red','blue')]
        preflight=evaluate(c,controls,root/'native_preflight',log=log)
        if preflight['recovered']!=len(controls):finish('stopped_at_gate','Native recovery mechanism failed',preflight=preflight);return
        demonstrations=collect(c,root/'demonstrations',log);data=load_data(demonstrations)
        teacher=evaluate(c,recovery_jobs(c),root/'teacher_development',log=log)
        if teacher['recovered']!=teacher['n']:finish('stopped_at_gate','Positive controls did not cover all development cases',teacher=teacher);return
        fitted=bc(c,data,root/'bc',signature,teacher,log)
        if not fitted['qualified']:finish('stopped_at_gate','BC failed deterministic recovery or motion gate; PPO not started',bc=fitted,formal_training_steps=0);return
        result=ppo(c,data,fitted['checkpoint'],root/'ppo',signature,teacher,log)
        # Selected solely on development. Test once, without reselection on this seed set.
        heldout_teacher=evaluate(c,recovery_jobs(c,test=True),root/'teacher_heldout',log=log)
        if heldout_teacher['recovered']!=heldout_teacher['n']:finish('stopped_at_gate','Held-out positive controls failed; test policy not evaluated',ppo=result,teacher=heldout_teacher);return
        heldout=evaluate(c,recovery_jobs(c,test=True),root/'heldout',result['checkpoint'],log)
        decision=quality(heldout,heldout_teacher);write(root/'heldout/gate.json',decision)
        if not decision['passed']:finish('stopped_at_gate','Held-out recovery/motion gate failed',bc=fitted,ppo=result,heldout=decision);return
        chase_jobs=[dict(seed=c['dev_seed_start']+60000+101*i,side=s,course='chase') for i in range(6) for s in ('red','blue')]
        retention=evaluate(c,chase_jobs,root/'composition_chase',result['checkpoint'],log)
        base=execution[c['execution']]
        if not chase_pass(retention,base):finish('stopped_at_gate','Recovery composition degraded frozen chase',bc=fitted,ppo=result,heldout=decision,retention=retention);return
        from .fullmatch import compare
        full=compare(c,result['checkpoint'],root/'full_development',log)
        if not full['gate']['passed']:finish('stopped_at_gate','Matched full-game non-regression gate failed; no model promoted.',bc=fitted,ppo=result,heldout=decision,retention=retention,full_development=full);return
        finish('pilot_complete','Pilot complete; recovery candidate is experimental and is not a deployment promotion.',bc=fitted,ppo=result,heldout=decision,retention=retention,full_development=full)
    except BaseException as exc:
        log(status='failed',error=repr(exc));raise
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
