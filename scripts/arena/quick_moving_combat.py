"""Bounded, frozen-policy paired moving-combat diagnostic. No training."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time
import statistics
import numpy as np
import torch
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rm_rl.continuous_scratch.env import Env
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_scratch.train import load_model
from rm_rl.continuous_scratch.runtime import write
from rm_rl.continuous.env import sentry
from rm_rl.waypoint import protocol27 as protocol
from rm_rl.waypoint.multiteacher_v3_recovery import InputState,allowed_goal
from rm_rl.waypoint.radar_sim import Predictor
from rm_rl.waypoint.goal_filter import GoalFilter
from rm_rl.waypoint.radar import canonical_xy


class CombatEnv(Env):
    def __init__(self,c,layout):
        super().__init__(c)
        weapon=self.low.weapon
        self.low.weapon=lambda robot,ctx,**kw:weapon(robot,ctx,**{**kw,'reach':5.})
        self.layout=layout;self.geometry.pair=lambda rng:tuple(np.array(p,dtype=float) for p in layout['pair'])
        self.route=[np.array(p,dtype=float) for p in layout['route']]
        self.continuous_route=[np.array(layout['pair'][1],dtype=float),*self.route]
        self.route_index=1;self.route_direction=1
        self.geometry.next_target=lambda position,ego,rng:self.target_goal.copy()
        self.first_damage_s=None;self.first_hit_position=None;self.first_hit_distance=None
        self.first_shot_s=None;self.minimum_hp=400.;self.post_start_rejected=0;self.in_range_s=0.;self.minimum_distance=math.inf
        self.move_damage=0.;self.last_target_hp=None;self.ever_shot=False

    def commands(self):
        t=float(self.frame['time'])
        # Identical timed waypoints for all policies; no policy-dependent target
        # selection and no teleports. The physics/navigation still execute them.
        if self.c.get('continuous_target_path'):
            target=self.target(self.frame);xy=canonical_xy(target['x'],target['y'],self.side)
            if math.dist(xy,self.continuous_route[self.route_index])<.5:
                if self.route_index==len(self.continuous_route)-1:self.route_direction=-1
                elif self.route_index==0:self.route_direction=1
                self.route_index+=self.route_direction
            self.target_goal=self.continuous_route[self.route_index].copy()
        else:self.target_goal=self.route[int(t//6)%len(self.route)].copy()
        self.next_retarget=1e12
        cmd=super().commands()
        if cmd[self.side]['7'].get('fire'):
            if self.first_shot_s is None:self.first_shot_s=t
        return cmd

    def step(self,goal,trace=False):
        own=sentry(self.frame,self.side);foe=self.target(self.frame);before_t=float(self.frame['time'])
        own_xy=(own['x'],own['y']);damage_before=self.stats['target_damage']
        result=super().step(goal,trace)
        after=sentry(self.frame,self.side);target=self.target(self.frame)
        dt=float(self.frame['time'])-before_t
        distance=math.hypot(after['x']-target['x'],after['y']-target['y'])
        self.minimum_distance=min(self.minimum_distance,distance);self.in_range_s+=dt*(distance<=10)
        dealt=self.stats['target_damage']-damage_before
        if dealt>0 and self.first_damage_s is None:
            self.first_damage_s=float(self.frame['time']);self.first_hit_position=[after['x'],after['y']];self.first_hit_distance=distance
        if math.dist(own_xy,(after['x'],after['y']))/max(dt,1e-9)>.2:self.move_damage+=dealt
        self.minimum_hp=min(self.minimum_hp,after['hp'])
        self.post_start_rejected+=bool(before_t>0 and self.command.rejected)
        if 'episode' in result:
            r=result['episode'];r.update(first_damage_s=self.first_damage_s,first_shot_s=self.first_shot_s,
                first_hit_distance=self.first_hit_distance,minimum_hp=self.minimum_hp,minimum_distance=self.minimum_distance,
                time_within_10m_s=self.in_range_s,moving_damage=self.move_damage,
                post_startup_invalid_fraction=(r['invalid_fraction'] if self.c.get('startup_wait_s') else self.post_start_rejected/max(1,self.stats['decisions']-1)),
                own_dead=not after['alive'],target_dead=not target['alive'])
        return result


def job(args):
    c,layout,side,mode,out=args;torch.set_num_threads(1)
    env=CombatEnv(c,layout);h=None;v3state=None;v3filter=None;predictor=None;model=None
    if mode=='new':model,_=load_model(c['new_checkpoint']);h=torch.zeros(1,model.hidden)
    if mode=='v3':
        predictor=Predictor(c['v3_checkpoint'],'radar27-multiteacher-v3-recovery-v2');v3state=InputState();v3filter=GoalFilter(1.,2.)
    rows=[];wall=time.monotonic();first=None;last=None
    try:
        obs=env.reset(layout['seed'],side,'combat')
        while True:
            f=obs['obs'];now=float(env.frame['time'])
            located=all(protocol.value(f,'ally.7.'+k) is not None for k in ('x','y'))
            if mode=='new':
                with torch.no_grad():d,_,h=model(torch.from_numpy(f)[None,None],h)
                goal=decode(d.sample(True)[0,0].numpy(),f)
            elif mode=='stay':
                goal=np.array([protocol.value(f,'ally.7.x') or 0.,protocol.value(f,'ally.7.y') or 0.])
            elif mode=='v3':
                features=v3state.update(f[:protocol.FEATURE_DIM],now)
                if not located:goal=np.array([0.,0.]);v3filter.reset()
                else:
                    proposal=predictor.predict(features)
                    if v3filter.current is not None and not allowed_goal(v3filter.current,features):v3filter.reset()
                    hp=protocol.value(f,'ally.7.hp');mx=protocol.value(f,'ally.7.max_hp');ammo=protocol.value(f,'ally.7.allowance')
                    urgent=bool(np.allclose(proposal,predictor.supply_anchor) and ((ammo is not None and ammo<30) or (hp is not None and mx and hp/mx<.24)))
                    goal=v3filter.update(proposal,now,urgent=urgent)
            else:raise ValueError(mode)
            obs=env.step(goal,trace=True);rows.append(obs['trace'])
            if obs['done']:break
        r=obs['episode'];r.update(policy=mode,wall_total_s=time.monotonic()-wall,layout=layout)
        folder=Path(out)/mode;folder.mkdir(parents=True,exist_ok=True);path=folder/f"{layout['seed']}-{side}.json";write(path,r)
        with gzip.open(path.with_suffix('.jsonl.gz'),'wt') as f:
            for row in rows:f.write(json.dumps(row)+'\n')
        return r
    finally:env.close()


def summarize(rows,out,c):
    groups={}
    keys=('target_damage','damage_taken','target_dead','own_dead','duration_s','path_length_m','target_path_m','distance_reduction','time_within_10m_s','moving_damage','post_startup_invalid_fraction',
          'raw_invalid_fraction','projected_fraction','effective_invalid_fraction','fire_request_cycles','target_locally_visible_cycles','local_control_cycles')
    for mode in ('new','v3','stay'):
        rs=[r for r in rows if r['policy']==mode]
        first=[r['first_damage_s'] for r in rs if r['first_damage_s'] is not None]
        groups[mode]=dict(n=len(rs),means={k:statistics.mean(r.get(k,0) for r in rs) for k in keys} if rs else {},
            damaging_episodes=sum(r['target_damage']>0 for r in rs),first_damage_s_among_hits=statistics.mean(first) if first else None,
            median_first_damage_s_among_hits=statistics.median(first) if first else None)
    index={(r['seed'],r['side'],r['policy']):r for r in rows};paired={}
    for a,b in [('new','v3'),('new','stay')]:
        pairs=[(r,index[(r['seed'],r['side'],b)]) for r in rows if r['policy']==a and (r['seed'],r['side'],b) in index]
        paired[a+'_minus_'+b]=dict(n=len(pairs),damage_delta=statistics.mean(x['target_damage']-y['target_damage'] for x,y in pairs) if pairs else None,
            more_damage=sum(x['target_damage']>y['target_damage'] for x,y in pairs),equal_damage=sum(x['target_damage']==y['target_damage'] for x,y in pairs),
            less_damage=sum(x['target_damage']<y['target_damage'] for x,y in pairs))
    report=dict(groups=groups,paired=paired,completed=len(rows),expected=8*len(c.get('evaluated_policies',['new','v3','stay'])),config=c,
        limitations=['Frozen checkpoint; no parameter update during the test. Inspect the checkpoint training stage separately.',
            'Four geometries with red/blue paired: eight rollouts per policy are not eight independent geometries.',
            'Short moving-target exercise, not a full-match comparison or deployment qualification.',
            'V3 retains task gate and 1s/2s hysteresis; all policies use 1Hz goals, common geometry guard, navigation, weapons, sensor channels and target controller.',
            'Both robots use an artificial 5m fire-permission distance for this movement diagnostic, not a claim about real shooting range.',
            'Only the active enemy sentry is detected; other robots idle. Own ammo=500, target ammo=150, target max HP=400.',
            'Enemy route is prescribed equally; timed mode pauses at early waypoint arrival, continuous mode advances on arrival and reverses at route ends. Physics/collisions can change realized paths.',
            'Early termination on either death: mean damage is capped at one target life. First-hit and kill times distinguish equal-damage outcomes.',
            'First-hit time is sampled at 1Hz decision boundaries; misses are reported separately, not assigned zero time.'])
    write(Path(out)/'summary.json',report);write(Path(out)/'results.json',rows)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='rm_runs/radar27_scratch_v2_quick_combat');p.add_argument('--probe',action='store_true')
    p.add_argument('--config',default='configs/radar/continuous_scratch_v2.json');p.add_argument('--manifest');p.add_argument('--checkpoint');p.add_argument('--policies',nargs='+',choices=['new','v3','stay'],default=['new','v3','stay']);p.add_argument('--continuous-target',action='store_true');a=p.parse_args()
    c=json.loads((ROOT/a.config).read_text());c['horizon_s']=60;c['test_weapon_reach_m']=5.;c['target_waypoint_min_distance_from_ego_start_m']=8.5
    c['continuous_target_path']=a.continuous_target;c['evaluated_policies']=a.policies
    c['new_checkpoint']=str(ROOT/(a.checkpoint or 'rm_runs/radar27_continuous_scratch_v2/last.pt'));c['v3_checkpoint']=str(ROOT/'rm_runs/radar27_multiteacher_v3_recovery_v2/model/best.pt')
    out=ROOT/a.out;out.mkdir(parents=True,exist_ok=True)
    if (out/'results.json').exists():raise ValueError('Use a new output directory; existing results are immutable')
    e=Env(c);layouts=[]
    for seed in ([] if a.manifest else range(920100,920104)):
        rng=np.random.default_rng(seed)
        for attempt in range(15000):
            start=rng.uniform([1.,1.],[27.,14.]);angle=rng.uniform(-math.pi,math.pi)
            target=start+rng.uniform(10.5,12.5)*np.array([math.cos(angle),math.sin(angle)])
            if e.geometry.clear(start,target):break
        else:raise RuntimeError('No valid long corridor')
        route=[];pos=target.copy();route_rng=np.random.default_rng(seed+800)
        for _ in range(10):
            for _attempt in range(30):
                proposal=e.geometry.next_target(pos,start,route_rng)
                if math.dist(proposal,start)>=8.5 and math.dist(proposal,pos)>.8:
                    pos=proposal;break
            route.append(pos.tolist())
        layouts.append(dict(seed=seed,pair=[start.tolist(),target.tolist()],route=route))
    e.close()
    if a.manifest:layouts=json.loads((ROOT/a.manifest).read_text())['layouts']
    c['layouts']=layouts;c['checkpoint_sha256']={k:hashlib.sha256(Path(c[k+'_checkpoint']).read_bytes()).hexdigest() for k in ('new','v3')}
    write(out/'manifest.json',c)
    if a.probe:
        for mode in ('new','v3','stay'):
            r=job((c,layouts[0],'red',mode,str(out/'probe')))
            print(mode,{k:r.get(k) for k in ['target_damage','target_path_m','path_length_m','first_damage_s','wall_total_s']},flush=True)
        return
    jobs=[(c,l,side,mode,str(out)) for l in layouts for side in ('red','blue') for mode in a.policies]
    started=time.monotonic();rows=[]
    with ProcessPoolExecutor(max_workers=8,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(job,j) for j in jobs]
        for f in as_completed(futures):
            r=f.result();rows.append(r)
            progress=dict(completed=len(rows),total=len(jobs),status='complete' if len(rows)==len(jobs) else 'running',wall_s=time.monotonic()-started,last=dict(policy=r['policy'],seed=r['seed'],side=r['side'],damage=r['target_damage']))
            write(out/'progress.json',progress);print(json.dumps(progress),flush=True)
    summarize(rows,out,c)

if __name__=='__main__':main()
