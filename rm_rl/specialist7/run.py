"""Gate-driven director. Failed specialists are never automatically integrated."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import time

from .runtime import ROOT,fingerprint
from .train import branch
from .evaluate import full_evaluate,skill_evaluate,chase_evaluate,chase_pass,promotion
from rm_rl.continuous_tasks.common import write,digest


def record_event(root,**extra):
    row={'time':time.time()};row.update(extra)
    write(root/'progress.json',row)
    with (root/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    print(json.dumps(row,allow_nan=False),flush=True)


def import_verified_baselines(c,root,signature,hashes):
    """Reuse only completed baselines whose executed dependencies are identical.

    The staged change fixes defense-only trainer memory masks; that module is
    never executed by full/chase baseline workers. No training weights imported.
    """
    from .evaluate import aggregate,full_jobs
    previous=Path(c['baseline_reuse_from']);old=json.loads((previous/'manifest.json').read_text())
    progress=json.loads((previous/'progress.json').read_text())
    maintenance_failure=(progress['status']=='failed' and progress.get('error')=="TypeError(\"dict() got multiple values for keyword argument 'time'\")" and (previous/'PAUSE').exists())
    if (previous/'RUNNING').exists() or not (progress['status']=='paused' or maintenance_failure):raise ValueError('Previous director is not cleanly stopped')
    if list(previous.glob('recovery_*/last.pt')):
        import torch
        for p in previous.glob('recovery_*/last.pt'):
            if torch.load(p,map_location='cpu',weights_only=False)['steps']!=0:raise ValueError('Cannot discard previously sampled training')
    for key in set(c)|set(old['config']):
        if key in ('output','preflight_receipt','baseline_reuse_from'):continue
        if c.get(key)!=old['config'].get(key):raise ValueError('Baseline execution configuration differs: '+key)
    allowed={str(ROOT/'rm_rl/specialist7/defense.py'),str(ROOT/'rm_rl/specialist7/run.py')}
    differences=[p for p,h in old['hashes'].items() if digest(p)!=h]
    if not set(differences)<=allowed:raise ValueError('Executed baseline dependency changed: '+repr(differences))
    source=previous/'development_baselines'
    if json.loads((source/'progress.json').read_text())!=dict(status='complete',completed=20,total=20):raise ValueError('Full baselines are not complete')
    rows=json.loads((source/'results.json').read_text());expected={json.dumps(j,sort_keys=True) for j in full_jobs(c)}
    observed={(r['policy'],json.dumps(r['job'],sort_keys=True)) for r in rows}
    if len(rows)!=20 or observed!={(label,job) for label in ('chase','v3') for job in expected} or any(not r['metrics']['finished'] for r in rows):raise ValueError('Unexpected baseline rows')
    shutil.copytree(source,root/'development_baselines',dirs_exist_ok=True)
    for path in (root/'development_baselines').glob('*/*/result.json'):
        row=json.loads(path.read_text())
        if digest(path.parent/'trace.jsonl.gz')!=row['trace_sha256']:raise ValueError('Baseline trace changed')
        if row.get('fingerprint') not in (old['fingerprint'],signature):raise ValueError('Unexpected baseline provenance')
        row.update(fingerprint=signature,reused_from=str(source/path.relative_to(root/'development_baselines')),original_fingerprint=old['fingerprint'])
        write(path,row)
    converted=[json.loads(p.read_text()) for p in (root/'development_baselines').glob('*/*/result.json')]
    write(root/'development_baselines/results.json',converted);baseline=aggregate(converted);write(root/'development_baselines/summary.json',baseline)
    chase_source=previous/'chase_baseline';retention=json.loads((chase_source/'summary.json').read_text())
    if retention['n']!=12:raise ValueError('Incomplete chase regression baseline')
    shutil.copytree(chase_source,root/'chase_baseline',dirs_exist_ok=True)
    receipt=dict(passed=True,previous=str(previous),full_matches_reused=20,chase_episodes_reused=12,
                 changed_files=differences,reason='Only defense trainer reset separation and director provenance changed; all executed baseline dependencies match.',
                 previous_training_samples=0,original_fingerprint=old['fingerprint'])
    receipt['previous_director_status']=progress
    write(root/'baseline_reuse_receipt.json',receipt)
    return baseline,retention


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/radar/specialists7_v1.json');p.add_argument('--resume',action='store_true');a=p.parse_args()
    c=json.loads((ROOT/a.config).read_text());root=Path(c['output']);root.mkdir(parents=True,exist_ok=True)
    lock=(root/'run.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    receipts=json.loads(Path(c['preflight_receipt']).read_text())
    if not receipts['passed']:raise RuntimeError('Preflight did not pass')
    for path,sha in receipts['hashes'].items():
        if digest(path)!=sha:raise ValueError('Preflight-tested file changed: '+path)
    original=digest(c['chase'])
    if original!=c['chase_sha256']:raise ValueError('Frozen chase differs from the agreed checkpoint')
    signature,hashes=fingerprint(c)
    manifest=dict(schema=c['schema'],config=c,hashes=hashes,fingerprint=signature,training_cap=98304,full_match_cap=100,
                  explicit_rule_selector=True,no_shared_trainable_parameters=True,no_combined_ppo=True,
                  inputs='334 protocol/history, internal static geometry; own weak stays audit/reward-only')
    if (root/'manifest.json').exists():
        if not a.resume or json.loads((root/'manifest.json').read_text())!=manifest:raise ValueError('Existing or changed run; cannot resume')
    else:
        write(root/'manifest.json',manifest)
        snapshots={}
        for path,sha in hashes.items():
            source=Path(path)
            try:relative=source.relative_to(ROOT)
            except ValueError:relative=Path('external')/(sha[:12]+'-'+source.name)
            target=root/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
            snapshots[path]=str(target.relative_to(root))
        write(root/'source_snapshot.json',snapshots)
    write(root/'RUNNING',dict(pid=os.getpid(),started=time.time(),fingerprint=signature))
    def log(**extra):
        record_event(root,**extra)
    def stop(reason,**extra):
        write(root/'decision.json',dict(promoted=False,reason=reason,frozen_chase_unchanged=digest(c['chase'])==original,**extra))
        log(status='stopped_at_gate',reason=reason,**extra)
        (root/'RESULT.md').write_text('# 专项验收结果\n\n状态：在门槛处停止，未晋级。\n\n原因：'+reason+'\n\n冻结追击权重保持原样。详细记录见 decision.json、branches.json 和各分支检查结果。\n')
    try:
        log(status='baseline_evaluation',note='20 full development matches and12 chase retention episodes')
        if c.get('baseline_reuse_from'):
            baseline,chase_baseline=import_verified_baselines(c,root,signature,hashes)
            log(status='baselines_reused',full=20,chase_episodes=12,previous=c['baseline_reuse_from'])
        else:
            baseline=full_evaluate(c,{'chase':{},'v3':{}},root/'development_baselines',signature,log=log)
            chase_baseline=chase_evaluate(c,root/'chase_baseline',signature)
        results=[]
        for spec in c['branches']:
            result=branch(c,spec,root/spec['name'],signature,log);results.append(result)
            write(root/'branches.json',results)
            if result['status']=='paused':log(status='paused');return
        qualified=[r for r in results if r['qualified']]
        if not qualified:stop('Neither recovery expert passed all near/far/pressure gates',sampled_steps=sum(r['steps'] for r in results));return
        chosen=max(qualified,key=lambda r:tuple(r['best']['rank']));recovery=chosen['checkpoint']
        log(status='recovery_composition_validation',recovery=recovery)
        retention=chase_evaluate(c,root/'recovery_chase_regression',signature,recovery=recovery)
        if not chase_pass(retention,chase_baseline):stop('Recovery composition degraded chase',retention=retention);return
        composed=full_evaluate(c,{'recovery_combo':dict(recovery=recovery)},root/'recovery_development',signature,log=log)['recovery_combo']
        from .quality import check_folders
        decision=promotion(composed,baseline);decision['functional_and_group_quality']=check_folders(root/'recovery_development',root/'development_baselines')
        decision['passed']=decision['passed'] and decision['functional_and_group_quality']['passed'];write(root/'recovery_promotion.json',decision)
        if not decision['passed']:stop('Recovery composition failed full-match non-regression',comparison=decision);return
        dc=dict(c,qualified_recovery=recovery)
        log(status='defense_baseline')
        skill_evaluate(dc,'defense',c['chase'],root/'defense_skill_baseline',signature)
        spec=dict(name='defense',kind='defense',seed=20261114,offset=200000,steps=32768)
        defense_result=branch(dc,spec,root/'defense',signature,log)
        if defense_result['status']=='paused':log(status='paused');return
        if not defense_result['qualified']:stop('Defense expert failed its functional gates');return
        defense=defense_result['checkpoint']
        retention=chase_evaluate(c,root/'final_chase_regression',signature,recovery=recovery,defense=defense)
        if not chase_pass(retention,chase_baseline):stop('Final composition degraded chase',retention=retention);return
        final_dev=full_evaluate(c,{'candidate':dict(recovery=recovery,defense=defense)},root/'final_development',signature,log=log)['candidate']
        decision=promotion(final_dev,baseline);decision['functional_and_group_quality']=check_folders(root/'final_development',root/'development_baselines')
        decision['passed']=decision['passed'] and decision['functional_and_group_quality']['passed'];write(root/'final_promotion.json',decision)
        if not decision['passed']:stop('Final composition failed full-match non-regression',comparison=decision);return
        log(status='heldout_test',total=60)
        final=full_evaluate(c,{'candidate':dict(recovery=recovery,defense=defense),'v3':{},'original_recovery':{}},root/'test_full',signature,test=True,log=log)
        if digest(c['chase'])!=original:raise AssertionError('Frozen chase changed')
        changed=[path for path,sha in hashes.items() if digest(path)!=sha]
        if changed:raise RuntimeError('Frozen dependencies changed during run: '+repr(changed))
        from rm_rl.continuous_tasks.report import paired
        full_rows=json.loads((root/'test_full/results.json').read_text())
        comparisons={ref:paired(full_rows,'candidate',ref) for ref in ('v3','original_recovery')}
        stable=all(r['metrics']['win']['interval95'][0]>0 and r['metrics']['enemy_control_fraction']['interval95'][1]<=0 for r in comparisons.values())
        write(root/'decision.json',dict(promoted=False,development_passed=True,heldout=final,paired=comparisons,recovery=recovery,defense=defense,
              stable_improvement_supported=stable,
              reason='Heldout supports improvement; experimental candidate available for review.' if stable else 'Heldout improvement remains uncertain or gates are not met; retain frozen baseline.',frozen_chase_unchanged=True))
        lines=['# 专项组合完整验证','','完整评测100场：开发40场，独立终测60场。','','|系统|终测胜场|平均伤害|平均死亡|敌控时间比例|','|---|---:|---:|---:|---:|']
        for label,m in final.items():lines.append(f"|{label}|{m['wins']:.0f}/{m['n']}|{m['damage_dealt']:.1f}|{m['deaths']:.2f}|{m['enemy_control_fraction']:.2%}|")
        lines+=['','稳定改善证据：'+str(stable),'原追击权重没有修改；高层模式选择为明确协议规则，专项执行为独立神经网络。','配对区间、分支门槛与完整结果见 decision.json。']
        (root/'RESULT.md').write_text('\n'.join(lines)+'\n')
        log(status='complete',development_full=40,test_full=60,frozen_chase_unchanged=True)
    except BaseException as exc:
        log(status='failed',error=repr(exc));raise
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
