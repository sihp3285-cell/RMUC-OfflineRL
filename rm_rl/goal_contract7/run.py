"""Persistent, resumable campaign. An unqualified branch never blocks the other."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import traceback
import torch
from rm_rl.continuous_tasks.common import write,ROOT,digest
from .common import event,fingerprint,verify


def branch(c,kind,signature):
    from .training import load_data,bc,ppo,require_gpu
    from .evaluate import evaluate,jobs,quality
    from .demonstrations import collect
    from .regression import retention
    root=Path(c['output'])/kind;root.mkdir(parents=True,exist_ok=True)
    local={**c,'kind':kind,'output':str(root),'initial_checkpoint':c['chase'] if kind=='chase' else c['current_recovery']}
    log=lambda **fields:event(root,branch=kind,**fields)
    try:
        require_gpu();verify(local);log(status='teacher_development',device=torch.cuda.get_device_name())
        teacher=evaluate(local,jobs(local),root/'teacher_development',None,log)
        teacher_gate=quality(teacher,teacher);write(root/'teacher_gate.json',teacher_gate)
        if not teacher_gate['passed']:
            result=dict(qualified=False,reason='Public-map teacher fails development; routes need execution work',teacher_gate=teacher_gate,formal_ppo_decisions=0)
        else:
            rows=collect(local,root/'demonstrations',log);data=load_data(rows)
            initial=bc(local,data,root/'bc',signature,teacher,log)
            if not initial['qualified']:result=initial
            else:
                regression=retention(local,initial['checkpoint'],root/'bc'/'retention',log)
                if not regression['passed']:result=dict(qualified=False,reason='BC old-skill retention gate failed',retention=regression)
                else:
                    trained=ppo(local,data,initial['checkpoint'],root/'ppo',signature,teacher,log)
                    # Selection is frozen before one use of unseen skill conditions.
                    write(root/'frozen_selection.json',trained)
                    heldout=evaluate(local,jobs(local,True),root/'skill_final',trained['checkpoint'],log)
                    decision=quality(heldout,teacher);write(root/'skill_final'/'gate.json',decision)
                    result={**trained,'qualified':decision['passed'],'heldout_gate':decision}
        write(root/'complete.json',result);log(status='branch_qualified' if result['qualified'] else 'branch_stopped_at_gate',result=result)
        return dict(kind=kind,**result)
    except Exception:
        result=dict(kind=kind,qualified=False,reason=traceback.format_exc());write(root/'failure.json',result)
        log(status='branch_failed',error=result['reason']);return result



def staged_recovery(c,signature):
    from .training import load_data,bc,ppo,require_gpu
    from .evaluate import evaluate,jobs,quality
    from .demonstrations import collect
    from .regression import retention
    root=Path(c['output'])/'recovery';root.mkdir(parents=True,exist_ok=True)
    log=lambda **fields:event(root,branch='recovery',**fields)
    require_gpu();base={**c,'kind':'recovery'}
    teacher_overview=evaluate(base,jobs(base),root/'teacher_development',None,log)
    write(root/'teacher_overview.json',teacher_overview)
    source=c['current_recovery'];all_data=[];steps=epochs=0;stages=[]
    for i,course in enumerate(('near','mid','far')):
        stage=root/'stages'/course;stage.mkdir(parents=True,exist_ok=True)
        courses=list(('near','mid','far')[:i+1])
        local={**c,'kind':'recovery','output':str(stage),'initial_checkpoint':source,'collection_courses':[course],
            'eval_courses':courses,'train_courses':courses,'train_seed_start':c['train_seed_start']+20000*i,
            'demo_trajectories':(86,86,84)[i],'demo_max_attempts':128,'bc_epochs':(10,8,7)[i],
            'ppo_steps':(16384,16384,32768)[i],'critic_warmup_steps':max(0,2048-steps)}
        current=teacher_overview['courses'][course];threshold=.8 if course=='far' else .9
        if current['success_rate']<threshold:
            result=dict(kind='recovery',qualified=False,partial_checkpoint=source if stages else None,completed_courses=[s['course'] for s in stages],
                reason=course+' teacher execution not qualified; retain earlier course only',stages=stages,formal_ppo_decisions=steps)
            write(root/'complete.json',result);log(status='branch_stopped_at_gate',result=result);return result
        log(status='course_started',course=course,completed_courses=[s['course'] for s in stages],total_ppo_used=steps)
        teacher=evaluate(local,jobs(local),stage/'teacher',None,log)
        rows=collect(local,stage/'demonstrations',log);all_data.extend(load_data(rows))
        initial=bc(local,all_data,stage/'bc',signature,teacher,log);epochs+=initial['epoch']
        if not initial['qualified']:
            result=dict(kind='recovery',qualified=False,reason=course+' BC gate failed',stages=stages,formal_ppo_decisions=steps)
            write(root/'complete.json',result);return result
        regression=retention(local,initial['checkpoint'],stage/'bc'/'retention',log)
        if not regression['passed']:
            result=dict(kind='recovery',qualified=False,reason=course+' BC retention failed',retention=regression,stages=stages)
            write(root/'complete.json',result);return result
        trained=ppo(local,all_data,initial['checkpoint'],stage/'ppo',signature,teacher,log)
        steps+=trained['steps'];source=trained['checkpoint'];stages.append(dict(course=course,bc=initial,ppo=trained))
        assert steps<=65536 and epochs<=25
        write(root/'course_progress.json',dict(stages=stages,total_ppo_decisions=steps,total_bc_epochs=epochs))
    frozen=dict(checkpoint=source,stages=stages,formal_ppo_decisions=steps);write(root/'frozen_selection.json',frozen)
    heldout=evaluate(base,jobs(base,True),root/'skill_final',source,log);decision=quality(heldout,teacher_overview)
    result=dict(kind='recovery',qualified=decision['passed'],heldout_gate=decision,**frozen)
    write(root/'complete.json',result);return result


def safe_branch(c,kind,signature):
    if kind!='recovery':return branch(c,kind,signature)
    try:return staged_recovery(c,signature)
    except Exception:
        result=dict(kind=kind,qualified=False,reason=traceback.format_exc());root=Path(c['output'])/kind
        write(root/'failure.json',result);event(root,status='branch_failed',error=result['reason']);return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--preflight',required=True);p.add_argument('--smoke',required=True)
    a=p.parse_args();c=json.loads(Path(a.config).read_text());root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert torch.cuda.is_available(),'CUDA required; CPU fallback disabled'
    c['config_file']=str(Path(a.config).resolve());c['campaign_root']=str(root);c['preflight_receipt']=str(Path(a.preflight).resolve());c['native_smoke_root']=str(Path(a.smoke).resolve())
    signature,hashes=fingerprint(c)
    if (root/'manifest.json').exists():
        previous=json.loads((root/'manifest.json').read_text())
        if previous['signature']!=signature:raise ValueError('Changed campaign cannot resume in same directory')
    else:
        write(root/'manifest.json',dict(signature=signature,hashes=hashes))
        shutil.copytree(ROOT/'rm_rl/goal_contract7',root/'source'/'goal_contract7',ignore=shutil.ignore_patterns('__pycache__'))
    write(root/'resolved_config.json',c);write(root/'RUNNING',dict(pid=os.getpid(),gpu=torch.cuda.get_device_name()))
    log=lambda **fields:event(root,**fields)
    try:
        preflight=Path(a.preflight);receipt=json.loads((preflight/'receipt.json').read_text())
        qualified_hashes=json.loads((preflight/'qualified_source_hashes.json').read_text())
        if any(digest(p)!=h for p,h in qualified_hashes.items()):raise ValueError('Preflight source changed')
        eq=json.loads((preflight/'logging_equivalence.json').read_text());controls=json.loads((preflight/'positive_controls.json').read_text())
        assert len(eq)==4 and all(r['passed'] for r in eq)
        assert len(controls)==12
        qualified=[];states={}
        for kind in ('chase','recovery'):
            physical=[r for r in controls if r['job']['kind']==kind]
            smoke=json.loads((Path(a.smoke)/kind/'receipt.json').read_text())
            assert smoke['passed'] and smoke['actor_changed'] and smoke['device']=='cuda' and smoke['native_decisions']<=64
            good=len(physical)==6 and all(r['success'] for r in physical)
            states[kind]=dict(physical_successes=sum(r['success'] for r in physical),physical_total=len(physical),native_smoke=smoke,
                status='qualified_for_independent_training' if good else 'stopped_at_physical_gate')
            if good:qualified.append(kind)
        write(root/'branch_entry_gates.json',states)
        log(status='campaign_started',device=torch.cuda.get_device_name(),branches=qualified,entry_gates=states)
        results=[]
        with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as pool:
            futures=[pool.submit(safe_branch,c,kind,signature) for kind in qualified]
            for f in as_completed(futures):
                results.append(f.result());write(root/'branch_results.json',results)
                log(status='branch_finished',branch=results[-1]['kind'],qualified=results[-1]['qualified'])
        eligible={r['kind']:r['checkpoint'] for r in results if r['qualified']}
        if eligible:
            from .fullmatch import compare
            result=compare(c,eligible,root/'composition',log)
        else:result=dict(promoted=False,reason='No branch passed all skill gates',full_matches=0)
        write(root/'complete.json',dict(result=result,branches=results));log(status='campaign_complete',result=result)
    except BaseException:
        write(root/'failure.json',dict(error=traceback.format_exc()));log(status='campaign_failed',error=traceback.format_exc());raise
    finally:
        (root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
