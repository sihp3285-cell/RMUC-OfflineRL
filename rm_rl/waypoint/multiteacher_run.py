"""Paired, auditable composite-teacher rollouts. Full truth is evaluator-only.

This runner can collect composite demonstrations and compare composite/student/
reference policies with the same low-level executor and sensor conditions.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import copy
from dataclasses import asdict
import gzip
import json
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from . import radar_sim as sim, multiteacher as mt, protocol27, multiteacher_v2, multiteacher_v3
GATE_PROFILES={'v1':mt,'v2':multiteacher_v2,'v3':multiteacher_v3}
from .teachers import TracedSentryTeacher
from .goal_filter import GoalFilter
from .radar import canonical_xy

ASSAULT=sim.LEGACY_STRATEGIES+'/examples/claude_opus55_xhigh_2027_adaptive_2771_assault/strategy.py'
DEFAULT_TEACHERS={'balanced':sim.BASELINE,'conservative':sim.TEACHER,'assault':ASSAULT}
REFERENCE='rm_runs/radar27_baseline_v1/model/best.pt'

def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2));tmp.replace(path)

class Composite(sim.Candidate):
    def __init__(self,args,sdk):
        super().__init__(args,sdk,'baseline')
        self.teachers={n:TracedSentryTeacher(p,sdk) for n,p in args.teachers.items()}
        self.states={n:None for n in self.teachers}
        self.filter=GoalFilter(args.confirm_s,args.min_hold_s)
        self.selection=None
    def act(self,obs,state):
        self.goal=self.selected=self.proposed=None;self.filter_reason=None;self.decisions+=1
        suggestions={}
        for name,teacher in self.teachers.items():
            _,self.states[name]=teacher.act(copy.deepcopy(obs),self.states[name])
            if teacher.policy_errors:raise RuntimeError(f'{name}: {teacher.policy_error_messages}')
            suggestions[name]=canonical_xy(*teacher.last_goal,self.side) if teacher.last_goal is not None else None
        self.selection=mt.select_teacher(self.features,suggestions)
        i=self.selection['action']
        located=all(self.value(self.features,'ally.7.'+k) is not None for k in ('x','y'))
        if i is None or not located:
            self.fallbacks+=1;self.filter.reset();self.filter_reason='no_teacher_target' if i is None else 'missing_position'
        else:
            p=mt.ANCHORS[i];self.proposed=tuple(map(float,p))
            if self.filter.current is not None and not mt.allowed_goal(self.filter.current,self.features):self.filter.reset()
            if self.value(self.features,'ally.7.alive')==0:
                self.filter.reset();self.filter_reason='dead_reset'
            else:
                hp,mx,ammo=(self.value(self.features,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
                urgent=bool(i==3 and (ammo is not None and ammo<30 or hp is not None and mx and hp/mx<.24))
                p=self.filter.update(p,float(obs['time']),urgent=urgent);self.filter_reason=self.filter.reason
                self.held_decisions+=self.filter_reason=='held';self.urgent_decisions+=self.filter_reason=='urgent'
            self.selected=canonical_xy(float(p[0]),float(p[1]),self.side)
        return self.module.act(obs,state)

def run_one(args,seed,side,mode):
    global mt
    mt=GATE_PROFILES[mode.removeprefix('composite_') if mode.startswith('composite_') else args.gate_profile]
    torch.set_num_threads(1)
    a=SimpleNamespace(**vars(args),side=side,observation_schema=mt.SCHEMA,
        no_sentry_relay=False,no_ally_relay=False,no_enemy_feed=False,executor=sim.EXECUTOR_VERSION)
    a.teacher=a.teachers['conservative']
    m,base,opponent,sdk=sim.setup(a,seed)
    adapter=mt.MultiAdapter(sim.config(a),side,seed)
    if mode in ('composite','composite_v1','composite_v2'):candidate=Composite(a,sdk)
    else:
        if mode=='reference':a.ckpt=a.reference;a.observation_schema=protocol27.SCHEMA
        candidate=sim.Candidate(a,sdk,'radar_hysteresis' if mode=='reference' else mode)
    state=bs=os=None
    features=[];goals=[];egos=[];times=[];history=[];task_counts={k:0 for k in mt.MODES}
    selected_counts={k:0 for k in a.teachers};actions=[0]*5
    disagree=unsupported=0;control_time=0.;full_last=None;lost_at=None;recoveries=[];losses=0
    alive_missing_position=alive_ticks=0
    trace_path=Path(a.out)/side/f'trace-{mode}-{seed}.jsonl.gz'
    try:
        with gzip.open(trace_path,'wt') as trace:
            while m.status!='finished':
                frame=m.snapshot();f=adapter.observe(frame)
                candidate.features=f[:protocol27.FEATURE_DIM] if mode=='reference' else f
                task=mt.mode_from_features(f);task_counts[task]+=1
                before=sim.sample(frame,side)
                if before['alive']:
                    alive_ticks+=1
                    alive_missing_position+=any(protocol27.value(f,'ally.7.'+k) is None for k in ('x','y'))
                cmd,state,bs,os=sim.commands(m,side,candidate,state,base,bs,opponent,os)
                selection=candidate.selection if mode in ('composite','composite_v1','composite_v2') else None
                if selection:
                    name=selection['teacher'];i=selection['action']
                    valid=[v for v in selection['suggestion_actions'].values() if v is not None]
                    disagree+=len(set(valid))>1
                    unsupported+=sum(selection['suggestions'][n] is not None and v is None for n,v in selection['suggestion_actions'].items())
                    if name is not None:selected_counts[name]+=1;actions[i]+=1
                    if candidate.proposed is not None:
                        features.append(f);goals.append(candidate.proposed);egos.append(canonical_xy(before['x'],before['y'],side));times.append(frame['time'])
                for _ in range(2):
                    m.step(cmd)
                    if m.status=='finished':break
                after=m.snapshot();dt=after['time']-frame['time']
                position=frame['positions'][side+'_outpost']
                full=position['controller']==side and position['control']=='full'
                control_time+=dt*full
                if full_last is True and not full:losses+=1;lost_at=frame['time']
                if full_last is False and full and lost_at is not None:recoveries.append(frame['time']-lost_at);lost_at=None
                full_last=full
                h=dict(t=frame['time'],dt=dt,before=before,after=sim.sample(after,side),goal=candidate.goal)
                history.append(h)
                trace.write(json.dumps(dict(**h,proposed=candidate.proposed,task=task,task_reason=adapter.gate.reason,
                    control_state=getattr(adapter.gate,'control_state',None),control_evidence=getattr(adapter.gate,'control_evidence',None),
                    selection=selection,filter_reason=candidate.filter_reason,own_outpost_full_truth=full),ensure_ascii=False)+'\n')
        if a.collect and mode=='composite':
            if not features:raise RuntimeError('no composite labels')
            g=np.asarray(goals,dtype=np.float32)
            np.savez_compressed(Path(a.out)/side/f'match-{seed:04d}.npz',schema=np.asarray(mt.SCHEMA),
                features=np.asarray(features),goals=g,labels=g/[28,15],ego=np.asarray(egos,dtype=np.float32),
                time=np.asarray(times),seed=np.asarray(seed),side=np.asarray(side),
                observation_contract=np.asarray(json.dumps(mt.contract())),teacher_sha256=np.asarray(sim.sha(a.teachers['conservative'])),
                teacher_hashes=np.asarray(json.dumps({n:sim.sha(p) for n,p in a.teachers.items()})),sensor_config=np.asarray(json.dumps(asdict(sim.config(a)))))
        metrics=sim.metrics(history)
        metrics.update(own_outpost_full_fraction=control_time/m.time,own_outpost_control_losses=losses,
            recovered_control_events=len(recoveries),mean_control_recovery_s=float(np.mean(recoveries)) if recoveries else None,
            unresolved_control_loss_s=m.time-lost_at if lost_at is not None else 0.)
        return dict(seed=seed,side=side,mode=mode,observation_schema=a.observation_schema,winner=m.winner,duration_s=m.time,metrics=metrics,
            samples=len(features),task_counts=task_counts,selected_teachers=selected_counts,action_counts=actions,
            disagreement_ticks=disagree,unsupported_teacher_goals=unsupported,
            fallbacks=candidate.fallbacks,alive_missing_position_fraction=alive_missing_position/max(1,alive_ticks),
            prediction_errors=candidate.prediction_errors,candidate_policy_errors=candidate.policy_errors,
            teacher_policy_errors=sum(t.policy_errors for t in candidate.teachers.values()) if mode in ('composite','composite_v1','composite_v2') else 0,
            engine_hash=after.get('engine_hash'),rules_hash=after.get('rules_hash'))
    finally:m.close()

def main():
    global mt
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gate-profile',choices=['v1','v2','v3'],default='v1')
    p.add_argument('--out',required=True);p.add_argument('--collect',action='store_true')
    p.add_argument('--modes',nargs='+',choices=['composite','composite_v1','composite_v2','baseline','radar','radar_hysteresis','reference'],default=['composite','baseline'])
    p.add_argument('--matches',type=int,default=2);p.add_argument('--seed-start',type=int,default=16000)
    p.add_argument('--workers',type=int,default=12);p.add_argument('--duration',type=int,default=420)
    p.add_argument('--app',default=sim.APP);p.add_argument('--baseline',default=sim.BASELINE)
    p.add_argument('--opponent',default=sim.LEGACY_STRATEGIES+'/examples/claude_opus55_xhigh_2027_hold/strategy.py')
    p.add_argument('--ckpt');p.add_argument('--reference',default=REFERENCE)
    p.add_argument('--latency',type=float,default=.13);p.add_argument('--loss',type=float,default=.01);p.add_argument('--noise',type=float,default=0.)
    p.add_argument('--confirm-s',type=float,default=1.);p.add_argument('--min-hold-s',type=float,default=2.)
    p.add_argument('--resume',action='store_true');a=p.parse_args();a.teachers=DEFAULT_TEACHERS.copy();mt=GATE_PROFILES[a.gate_profile]
    if min(a.matches,a.workers,a.duration)<1 or len(set(a.modes))!=len(a.modes):p.error('invalid run dimensions')
    if any(m in a.modes for m in ('radar','radar_hysteresis')) and not a.ckpt:p.error('student requires ckpt')
    if a.collect and a.modes!=['composite']:p.error('collection runs composite only')
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    deps=[*Path(__file__).parent.glob('*.py'),*(Path(x) for x in a.teachers.values()),Path(a.baseline),Path(a.opponent),
          Path(a.app)/'config/rules.json',Path(a.app)/'simulation/target/release/rmuc-sim',*Path(a.app,'rmuc_arena').rglob('*.py')]
    if a.ckpt:deps.append(Path(a.ckpt))
    if 'reference' in a.modes:deps.append(Path(a.reference))
    config={k:v for k,v in vars(a).items() if k not in ('workers','resume')}
    manifest=json.loads(json.dumps(dict(config=config,contract=mt.contract(),gate_profiles={n:m.contract() for n,m in GATE_PROFILES.items()},sha256={str(p):sim.sha(p) for p in deps})))
    if (root/'manifest.json').exists():
        if not a.resume or json.loads((root/'manifest.json').read_text())!=manifest:p.error('resume config/source mismatch')
    else:
        if any(root.iterdir()):p.error('output not empty')
        write(root/'manifest.json',manifest)
    for side in ('red','blue'):(root/side).mkdir(exist_ok=True)
    rows=[];jobs=[]
    for seed in range(a.seed_start,a.seed_start+a.matches):
        for side in ('red','blue'):
            for mode in a.modes:
                f=root/side/f'result-{mode}-{seed}.json'
                if f.exists():
                    row=json.loads(f.read_text())
                    if (row['seed'],row['side'],row['mode'])!=(seed,side,mode):raise ValueError('result identity mismatch')
                    if not (root/side/f'trace-{mode}-{seed}.jsonl.gz').exists():raise ValueError('missing trace')
                    if a.collect and not (root/side/f'match-{seed:04d}.npz').exists():raise ValueError('missing shard')
                    rows.append(row)
                else:jobs.append((seed,side,mode))
    total=a.matches*2*len(a.modes)
    def save(status):
        rows.sort(key=lambda r:(r['seed'],r['side'],r['mode']));write(root/'results.json',rows)
        write(root/'progress.json',dict(status=status,completed=len(rows),total=total,workers=a.workers))
    save('running')
    try:
        with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
            futures=[pool.submit(run_one,a,*job) for job in jobs]
            for future in as_completed(futures):
                row=future.result();rows.append(row);write(root/row['side']/f"result-{row['mode']}-{row['seed']}.json",row);save('running')
                print(json.dumps(dict(completed=len(rows),total=total,seed=row['seed'],side=row['side'],mode=row['mode'],actions=row['action_counts'],tasks=row['task_counts'],metrics=row['metrics'])),flush=True)
        from .radar_matrix import aggregate
        write(root/'summary.json',aggregate(rows));save('complete')
    except BaseException:save('failed');raise

if __name__=='__main__':main()
