"""Versioned multi-opponent collection/evaluation with deployment hysteresis.

Truth is consumed only by protocol simulation and evaluator diagnostics. Students
receive their own checkpoint schema; legacy315 is a separately labeled system.
"""
import argparse
import copy
import gzip
import json
import multiprocessing
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch
from . import radar_sim as sim, protocol27, radar, multiteacher_v4 as mt
from .teachers import StrategyRunner,TracedSentryTeacher
from .observation import adapter as make_adapter,reader,MULTI_SCHEMAS
from .radar import canonical_xy
from .goal_filter import GoalFilter
from .defense_audit import DefenseAudit,HOME,ENEMY,near,contract as defense_contract


def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)


class CheckedRunner(StrategyRunner):
    def __init__(self,path,sdk):
        super().__init__(path,sdk);self.errors=[]
        if hasattr(self.module,'decide'):
            original=self.module.decide
            def checked(*args,**kw):
                try:return original(*args,**kw)
                except Exception as exc:self.errors.append(str(exc));raise
            self.module.decide=checked
    def act(self,obs,state):
        result=super().act(obs,state)
        if self.errors:raise RuntimeError(self.errors[:3])
        return result


class AuditPredictor(sim.Predictor):
    def predict(self,features):
        x=(features-self.mean)/self.std
        if not np.isfinite(x).all():raise ValueError('nonfinite input')
        start=time.perf_counter()
        with torch.no_grad():raw=self.model(torch.from_numpy(x.astype(np.float32))[None]).numpy()[0]
        self.inference_ms=(time.perf_counter()-start)*1000
        if not np.isfinite(raw).all():raise ValueError('nonfinite scores')
        masked=MULTI_SCHEMAS[self.schema].mask_logits(raw,features,self.anchors) if self.schema in MULTI_SCHEMAS else raw
        self.raw_scores=raw.tolist();self.masked_scores=[float(v) if np.isfinite(v) else None for v in masked]
        self.raw_action=int(np.argmax(raw));self.action=int(np.argmax(masked))
        return self.anchors[self.action]


class Composite(sim.Candidate):
    def __init__(self,args,sdk,teachers):
        super().__init__(args,sdk,'baseline');self.filter=GoalFilter(args.confirm_s,args.min_hold_s)
        self.mt=MULTI_SCHEMAS[args.observation_schema]
        self.radar_only=hasattr(self.mt,'teacher_suggestions')
        self.teachers={} if self.radar_only else {n:TracedSentryTeacher(p,sdk) for n,p in teachers.items()}
        self.memories={n:None for n in teachers}
        self.selection=None
    def act(self,obs,state):
        self.goal=self.selected=self.proposed=None;self.filter_reason=None;self.decisions+=1
        mt=self.mt
        suggestions=mt.teacher_suggestions(self.features) if self.radar_only else {}
        for name,t in self.teachers.items():
            _,self.memories[name]=t.act(copy.deepcopy(obs),self.memories[name])
            if t.policy_errors:raise RuntimeError(f'{name}: {t.policy_error_messages}')
            suggestions[name]=canonical_xy(*t.last_goal,self.side) if t.last_goal is not None else None
        self.selection=mt.select_teacher(self.features,suggestions)
        self.selection['information_source']='shared_protocol_features' if self.radar_only else 'native_arena_observation'
        i=self.selection['action']
        located=all(self.value(self.features,'ally.7.'+k) is not None for k in ('x','y'))
        if i is None or not located:
            self.fallbacks+=1;self.filter.reset();self.filter_reason='no_teacher_target' if i is None else 'missing_position'
        else:
            self.proposed=tuple(map(float,mt.ANCHORS[i]));goal=self.proposed
            if self.filter.current is not None and not mt.allowed_goal(self.filter.current,self.features):self.filter.reset()
            if self.value(self.features,'ally.7.alive')==0:self.filter.reset();self.filter_reason='dead_reset'
            else:
                hp,mx,ammo=(self.value(self.features,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
                urgent=bool(i==mt.ACTION_SPEC['supply_index'] and (ammo is not None and ammo<30 or hp is not None and mx and hp/mx<.24))
                goal=self.filter.update(goal,float(obs['time']),urgent=urgent);self.filter_reason=self.filter.reason
            self.selected=canonical_xy(*goal,self.side)
        return self.module.act(obs,state)


def goal_name(goal):
    if goal is None:return 'none'
    for name,point in zip(('own_central','point_a','point_b','supply','enemy_central'),(*HOME,(1.4,13.),ENEMY)):
        if near(goal,[point],.1):return name
    return 'other_coordinate'


def run_one(config_path,out,duration,seed,side,policy,opponent_name,collect):
    c=json.loads(Path(config_path).read_text());spec=c['policies'][policy];schema=spec['schema']
    module=MULTI_SCHEMAS.get(schema)
    torch.set_num_threads(1);sys.path.insert(0,c['app'])
    from rmuc_arena.engine import Match
    from rmuc_arena.models import mirrored_lineups
    sdk=str(Path(c['app'])/'rmuc_arena')
    args=SimpleNamespace(side=side,teacher=c['teachers']['conservative'],baseline=c['baseline'],
        observation_schema=schema,executor=sim.EXECUTOR_VERSION,ckpt=spec.get('ckpt'),
        confirm_s=c['hysteresis']['confirm_s'],min_hold_s=c['hysteresis']['min_hold_s'])
    if policy=='composite':candidate=Composite(args,sdk,c['teachers'])
    else:
        candidate=sim.Candidate(args,sdk,'baseline' if spec['kind']=='baseline' else 'radar_hysteresis')
        if spec['kind']=='student':candidate.predictor=AuditPredictor(spec['ckpt'],schema)
    from .navigation_probe import install
    install(candidate, spec.get('execution_variant','observe'))
    if 'fixed_goal' in spec:
        fixed=tuple(spec['fixed_goal'])
        candidate.predictor.predict=lambda features: np.asarray(fixed,dtype=np.float32)
        # Fixed-goal tests isolate execution; they are not deployment policy scores.
        candidate.predictor=SimpleNamespace(predict=candidate.predictor.predict,supply_anchor=np.asarray((1.4,13.)))
    sensor=__import__('rm_rl.waypoint.radar',fromlist=['RadarConfig']).RadarConfig(**c['sensor'])
    observation=make_adapter(schema,sensor,side,seed)
    base=CheckedRunner(c['baseline'],sdk);opponent=CheckedRunner(c['opponents'][opponent_name],sdk)
    match=Match(seed=seed,duration=duration,map_name='rmuc2027',lineups=mirrored_lineups(c['lineup'],'2027'))
    out=Path(out)/opponent_name/side;out.mkdir(parents=True,exist_ok=True)
    history=[];features=[];goals=[];egos=[];times=[];state=bs=os=None
    defense=DefenseAudit();missing=alive_ticks=0
    goals_s=Counter();proposals=Counter();teacher_counts=Counter();task_counts=Counter();reasons=Counter();pair_dis=Counter();pair_total=Counter()
    task_goals=Counter();hp_goals=Counter();mask_changes=0;infer=[];unsupported=0
    try:
        with gzip.open(out/f'trace-{policy}-{seed}.jsonl.gz','wt') as trace:
            while match.status!='finished':
                frame=match.snapshot();f=observation.observe(frame);candidate.features=f
                before=sim.sample(frame,side);t=float(frame['time'])
                get=lambda name:None if schema==radar.SCHEMA and name not in radar.FIELD_INDEX else reader(schema)(f,name)
                if before['alive']:
                    alive_ticks+=1;missing+=any(get('ally.7.'+k) is None for k in ('x','y'))
                cmd,state,bs,os=sim.commands(match,side,candidate,state,base,bs,opponent,os)
                if candidate.policy_errors or candidate.prediction_errors:raise RuntimeError('candidate error')
                gate=getattr(observation,'gate',None);task=gate.mode if gate else 'no_task_gate'
                task_counts[task]+=1;reason=gate.reason if gate else None
                if reason:reasons[reason]+=1
                selection=candidate.selection if policy=='composite' else None
                if selection:
                    if selection['teacher']:teacher_counts[selection['teacher']]+=1
                    unsupported+=sum(v is None and selection['suggestions'][n] is not None for n,v in selection['suggestion_actions'].items())
                    names=sorted(selection['suggestions'])
                    for i,a in enumerate(names):
                        for b in names[i+1:]:
                            ga,gb=selection['suggestions'][a],selection['suggestions'][b]
                            if ga is None or gb is None:continue
                            key=a+' vs '+b;pair_total[key]+=1;pair_dis[key]+=int(np.linalg.norm(np.subtract(ga,gb))>.05)
                    if collect and candidate.proposed is not None:
                        features.append(f);goals.append(candidate.proposed);egos.append(canonical_xy(before['x'],before['y'],side));times.append(t)
                for _ in range(2):
                    match.step(cmd)
                    if match.status=='finished':break
                after=match.snapshot();dt=after['time']-t
                actual=canonical_xy(*candidate.goal,side) if candidate.goal is not None else None
                position=canonical_xy(before['x'],before['y'],side)
                own=frame['positions'][side+'_outpost'];other='blue' if side=='red' else 'red'
                enemy_control=own['controller']==other and own['control'] in ('full','temporary')
                own_full=own['controller']==side and own['control']=='full'
                own_temp=own['controller']==side and own['control']=='temporary'
                threats=[r for r in frame['robots'] if r['team']==other and r['alive'] and int(r['slot']) in (1,3,4,7)
                    and near(canonical_xy(r['x'],r['y'],side),HOME,4)]
                danger=enemy_control or bool(threats)
                covered=any(r['team']==side and r['alive'] and int(r['slot']) in (1,3,4,7)
                    and near(canonical_xy(r['x'],r['y'],side),HOME[:1],.8) for r in frame['robots'])
                defense.update(t,dt,enemy_control=enemy_control,enemy_full=enemy_control and own['control']=='full',own_full=own_full,own_temporary=own_temp,
                    danger=danger,alive=bool(before['alive']),home_goal=near(actual,HOME,1),home_arrival=near(position,HOME,.8),covered=covered,advance_goal=near(actual,[ENEMY],.8))
                hp,mx,ammo=(get('ally.7.'+k) for k in ('hp','max_hp','ammo_proxy'))
                ratio=hp/mx if hp is not None and mx is not None and mx>0 else None
                name=goal_name(actual);proposed_name=goal_name(candidate.proposed)
                if before['alive']:
                    goals_s[name]+=dt;proposals[proposed_name]+=1;task_goals[task+'|'+name]+=dt
                    band='unknown' if ratio is None else 'low<25%' if ratio<.25 else 'mid25-65%' if ratio<.65 else 'high>=65%'
                    hp_goals[band+'|'+name]+=dt
                prediction=None
                if isinstance(candidate.predictor,AuditPredictor) and candidate.proposed is not None:
                    pred=candidate.predictor;infer.append(pred.inference_ms);mask_changes+=pred.raw_action!=pred.action
                    prediction=dict(raw_scores=pred.raw_scores,masked_scores=pred.masked_scores,raw_action=pred.raw_action,action=pred.action)
                h=dict(t=t,dt=dt,before=before,after=sim.sample(after,side),goal=candidate.goal);history.append(h)
                trace.write(json.dumps(dict(**h,position_canonical=position,goal_canonical=actual,proposed=candidate.proposed,
                    task=task,task_reason=reason,filter_reason=candidate.filter_reason,selection=selection,prediction=prediction,
                    execution_debug=candidate.execution_debug,executed_command=cmd.get(side,{}).get('7'),
                    radar_hp_ratio=ratio,radar_ammo=ammo,radar_own_control={k:get('ally.outpost.'+k) for k in ('ally_control_full','ally_control_temporary','enemy_control_full','enemy_control_temporary')},
                    own_outpost_truth=own,truth_danger=danger,truth_threat_slots=[int(r['slot']) for r in threats],truth_central_covered=covered,
                    gate_control_state=getattr(gate,'control_state',None)),ensure_ascii=False)+'\n')
        if collect:
            if not features:raise RuntimeError('no labels')
            g=np.asarray(goals,dtype=np.float32)
            np.savez_compressed(out/f'match-{seed:04d}.npz',schema=np.asarray(schema),features=np.asarray(features),goals=g,labels=g/[28,15],
                ego=np.asarray(egos,dtype=np.float32),time=np.asarray(times),seed=np.asarray(seed),side=np.asarray(side),opponent=np.asarray(opponent_name),
                observation_contract=np.asarray(json.dumps(module.contract())),teacher_sha256=np.asarray(sim.sha(c['teachers']['conservative'])),
                teacher_hashes=np.asarray(json.dumps({n:sim.sha(p) for n,p in c['teachers'].items()})),sensor_config=np.asarray(json.dumps(asdict(sensor))))
        metrics=sim.metrics(history);metrics.update(defense.finish())
        result=dict(seed=seed,side=side,policy=policy,opponent=opponent_name,schema=schema,kind=spec['kind'],duration_s=match.time,winner=match.winner,
            metrics=metrics,goal_time_s=dict(goals_s),proposal_counts=dict(proposals),task_goal_time_s=dict(task_goals),hp_goal_time_s=dict(hp_goals),
            task_counts=dict(task_counts),task_reasons=dict(reasons),teacher_selections=dict(teacher_counts),teacher_pair_disagreements=dict(pair_dis),teacher_pair_comparisons=dict(pair_total),
            unsupported_teacher_goals=unsupported,mask_changed_predictions=int(mask_changes),prediction_errors=candidate.prediction_errors,candidate_policy_errors=candidate.policy_errors,
            teacher_policy_errors=sum(x.policy_errors for x in candidate.teachers.values()) if policy=='composite' else 0,
            alive_missing_position_fraction=missing/max(1,alive_ticks),fallbacks=candidate.fallbacks,samples=len(features),
            inference_ms_p50=float(np.median(infer)) if infer else None,inference_ms_p95=float(np.percentile(infer,95)) if infer else None,
            defense_events=dict(captures=defense.captures,threats=defense.threats,advances=defense.advances),engine_hash=after.get('engine_hash'),rules_hash=after.get('rules_hash'))
        write(out/f'result-{policy}-{seed}.json',result);return result
    finally:match.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True)
    p.add_argument('--policies',nargs='+',required=True);p.add_argument('--opponents',nargs='+')
    p.add_argument('--matches',type=int,default=2);p.add_argument('--seed-start',type=int,required=True)
    p.add_argument('--duration',type=int,default=420);p.add_argument('--workers',type=int,default=12)
    p.add_argument('--collect',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    c=json.loads(Path(a.config).read_text());opponents=a.opponents or list(c['opponents'])
    if a.collect and a.policies!=['composite']:p.error('only composite collects labels')
    if min(a.matches,a.duration,a.workers)<1:p.error('invalid dimensions')
    if len(set(a.policies))!=len(a.policies) or len(set(opponents))!=len(opponents):p.error('duplicate policy/opponent')
    for n in a.policies:
        if n not in c['policies']:p.error('unknown policy')
    for n in opponents:
        if n not in c['opponents']:p.error('unknown opponent')
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    deps=[Path(a.config),*Path(__file__).parent.glob('*.py'),*Path(c['app'],'rmuc_arena').rglob('*.py'),Path(c['app'])/'config/rules.json',
        Path(c['app'])/'simulation/target/release/rmuc-sim',Path(c['baseline']),*(Path(x) for x in c['teachers'].values()),*(Path(c['opponents'][x]) for x in opponents)]
    deps.extend(Path(c['policies'][x]['ckpt']) for x in a.policies if c['policies'][x]['kind']=='student')
    manifest=dict(config=c,run={k:v for k,v in vars(a).items() if k not in ('resume','workers')},defense_metrics=defense_contract(),
        sha256={str(x):sim.sha(x) for x in deps})
    if (root/'manifest.json').exists():
        if not a.resume or json.loads((root/'manifest.json').read_text())!=manifest:p.error('resume source/config mismatch')
    else:
        if any(root.iterdir()):p.error('output not empty')
        write(root/'manifest.json',manifest)
    jobs=[];rows=[]
    for seed in range(a.seed_start,a.seed_start+a.matches):
        for opponent in opponents:
            for side in ('red','blue'):
                for policy in a.policies:
                    path=root/opponent/side/f'result-{policy}-{seed}.json'
                    if a.resume and path.exists():
                        row=json.loads(path.read_text())
                        if (row['seed'],row['side'],row['policy'],row['opponent'])!=(seed,side,policy,opponent):raise ValueError('result identity')
                        if not (path.parent/f'trace-{policy}-{seed}.jsonl.gz').exists():raise ValueError('missing trace')
                        if a.collect and not (path.parent/f'match-{seed:04d}.npz').exists():raise ValueError('missing data')
                        rows.append(row)
                    else:jobs.append((seed,side,policy,opponent))
    total=len(rows)+len(jobs)
    def save(status):
        rows.sort(key=lambda r:(r['seed'],r['opponent'],r['side'],r['policy']));write(root/'results.json',rows)
        write(root/'progress.json',dict(status=status,completed=len(rows),total=total,workers=a.workers,updated=time.time()))
    save('running')
    try:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(run_one,a.config,str(root),a.duration,*job,a.collect) for job in jobs]
            for f in as_completed(futures):
                row=f.result();rows.append(row);save('running')
                print(json.dumps(dict(completed=len(rows),total=total,policy=row['policy'],opponent=row['opponent'],side=row['side'],seed=row['seed'],
                    damage=row['metrics']['damage_dealt'],deaths=row['metrics']['deaths'],enemy_fraction=row['metrics']['enemy_control_fraction'],goals=row['goal_time_s'])),flush=True)
        save('complete')
    except BaseException:save('failed');raise

if __name__=='__main__':main()
