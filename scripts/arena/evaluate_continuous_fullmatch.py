"""Exactly 50 full matches: repaired original 20, V3 20, trained candidate 10."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl,gzip,hashlib,json,math,multiprocessing as mp,random,sys,time
from pathlib import Path
import numpy as np
import torch
ROOT=Path.cwd()
if not (ROOT/'rm_rl').exists():ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from rm_rl.continuous_scratch.train import load_model
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_scratch.boundary import Boundary,localization
from rm_rl.continuous_scratch.local_search import search_when_unobserved
from rm_rl.continuous_scratch.runtime import write
from rm_rl.continuous.control import MapGuard
from rm_rl.continuous.env import Executor,sentry
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig,canonical_xy
from rm_rl.waypoint.multiteacher_v3_recovery import InputState,allowed_goal
from rm_rl.waypoint.goal_filter import GoalFilter
from rm_rl.waypoint.radar_sim import Predictor,sample,metrics
from rm_rl.waypoint.research_run import CheckedRunner
from rm_rl.waypoint.defense_audit import DefenseAudit


def build_jobs(c):
    jobs=[]
    for opponent in c['opponents']:
        for offset in range(2):
            for side in ('red','blue'):
                for policy in (['original','v3','candidate'] if offset==0 else ['original','v3']):
                    jobs.append(dict(opponent=opponent,seed=c['seed_start']+offset,side=side,policy=policy))
    assert len(jobs)==50
    return jobs


def searched_weapon(original,robot,ctx,rate,**kwargs):
    shot=original(robot,ctx,**kwargs)
    # A real structure/drone aiming solution is also a valid target.
    if shot.get('aim') is not None:return shot
    return search_when_unobserved(robot,ctx.obs.get('enemies',[]),shot,rate)[0]


class Driver:
    def __init__(self,c,policy):
        self.c=c;self.policy=policy;self.model=None;self.h=None;self.goal=None;self.counts=Counter();self.times=[]
        self.command=Boundary(c['hysteresis'] if policy!='v3' else dict(deadband=0.,confirm_s=0.,min_hold_s=0.,cluster_radius=1.),c['boundary'])
        if policy=='v3':
            self.predictor=Predictor(c['checkpoints'][policy],'radar27-multiteacher-v3-recovery-v2');self.input=InputState();self.filter=GoalFilter(1.,2.)
        else:self.model,_=load_model(c['checkpoints'][policy]);self.h=torch.zeros(1,self.model.hidden)
    def update(self,base,now,guard):
        if localization(base) is None or __import__('rm_rl.waypoint.protocol27',fromlist=['value']).value(base,'ally.7.alive')==0:
            self.counts['unavailable_decisions']+=1;self.goal=None;self.command.filter.current=None;self.command.filter.pending=None
            if self.h is not None:self.h.zero_()
            if self.policy=='v3':self.input.update(base,now);self.filter.reset()
            return
        begin=time.perf_counter();f=self.command.vector(base,now)
        if self.policy=='v3':
            v=self.input.update(base,now);p=self.predictor.predict(v)
            if self.filter.current is not None and not allowed_goal(self.filter.current,v):self.filter.reset()
            from rm_rl.waypoint.protocol27 import value
            hp,mx,ammo=(value(base,'ally.7.'+k) for k in ('hp','max_hp','allowance'))
            urgent=bool(np.allclose(p,self.predictor.supply_anchor) and ((ammo is not None and ammo<30) or (hp is not None and mx and hp/mx<.24)))
            p=self.filter.update(p,now,urgent=urgent)
        else:
            with torch.no_grad():d,_,self.h=self.model(torch.from_numpy(f)[None,None],self.h)
            p=decode(d.sample(True)[0,0].numpy(),f)
        self.goal=self.command.apply(base,p,now,guard);self.times.append((time.perf_counter()-begin)*1000)
        self.counts['active_decisions']+=1
        for k in ['raw_invalid','projected','unresolved']:self.counts[k]+=self.command.last[k]
        self.counts['effective_invalid']+=self.goal is not None and not guard.valid(self.goal)
        self.counts['reason.'+self.command.last['reason']]+=1


def run_one(c,job,out,signature,duration=None):
    torch.set_num_threads(1);random.seed(job['seed']);np.random.seed(job['seed']);sys.path.insert(0,c['app']);sys.path.insert(0,str(Path(c['app'])/'rmuc_arena'))
    from rmuc_arena.engine import Match,arena_map
    from rmuc_arena.models import mirrored_lineups
    from sdk import point_in_polygon
    side=job['side'];other='blue' if side=='red' else 'red';sdk=str(Path(c['app'])/'rmuc_arena');wall=time.monotonic()
    actor=Driver(c,job['policy']);guard=MapGuard(arena_map('rmuc2027'),margin=.4)
    executor=Executor(c['baseline'],sdk,side);weapon=executor.module.weapon
    executor.module.weapon=lambda robot,ctx,**kw:searched_weapon(weapon,robot,ctx,c['local_search_rad_s'],**kw)
    allies=CheckedRunner(c['baseline'],sdk);foes=CheckedRunner(c['opponents'][job['opponent']],sdk)
    sensor=ProtocolAdapter(RadarConfig(**c['sensor']),side,job['seed']+193)
    match=Match(seed=job['seed'],duration=duration or c['duration'],map_name='rmuc2027',lineups=mirrored_lineups(c['lineup'],'2027'))
    folder=Path(out)/job['opponent']/side;folder.mkdir(parents=True,exist_ok=True);name=f"{job['policy']}-{job['seed']}"
    history=[];defense=DefenseAudit();counts=Counter();areas=Counter();cells=set();goal_cells=set();next_decision=0.;states=[None,None,None]
    home=[z for z in match.arena['zones'] if z['id'] in (side+'_central',side+'_outpost')]
    supply=next(z for z in match.arena['zones'] if z['id']==side+'_supply');enemy_central=next(z for z in match.arena['zones'] if z['id']==other+'_central')
    def near_home(p,margin):return p is not None and any((z.get('polygon') and point_in_polygon(p[0],p[1],z['polygon'])) or math.dist(p,(z['x'],z['y']))<=z['radius']+margin for z in home)
    def advance(p):return p is not None and math.dist(p,(enemy_central['x'],enemy_central['y']))<=2.
    try:
        with gzip.open(folder/(name+'.jsonl.gz.tmp'),'wt',compresslevel=1) as trace:
            while match.status!='finished':
                frame=match.snapshot();t=float(frame['time']);base=sensor.observe(frame);fresh=t+1e-8>=next_decision
                if fresh:actor.update(base,t,guard);next_decision=t+1.
                goal=actor.goal if localization(base) is not None else None
                physical=None if goal is None else canonical_xy(*map(float,goal),side);executor.goal=goal
                if localization(base) is None:executor.goal=None;physical=None
                a=sample(frame,side)
                ours,states[0]=executor.act(match.observation(side,[7]),states[0])
                team,states[1]=allies.act(match.observation(side,[1,3,4,6]),states[1])
                enemy,states[2]=foes.act(match.observation(other,[1,3,4,6,7]),states[2])
                own={str(k):v for k,v in team.items() if str(k) in ('1','3','4','6')};own.update({str(k):v for k,v in ours.items() if str(k)=='7'})
                commands={side:own,other:enemy}
                counts['allies_command_cycles']+=set(own).issuperset({'1','3','4','6'})
                for _ in range(2):
                    match.step(commands)
                    if match.status=='finished':break
                after=match.snapshot();b=sample(after,side);dt=float(after['time'])-t
                history.append(dict(t=t,dt=dt,before=a,after=b,goal=physical))
                own_position=(a['x'],a['y']);position=frame['positions'][side+'_outpost'];enemy_control=position['controller']==other
                ground=[r for r in frame['robots'] if r['team']==other and r['alive'] and int(r['slot']) in (1,3,4,7)]
                danger=enemy_control or any(near_home((r['x'],r['y']),4.) for r in ground)
                covered=any(r['team']==side and r['alive'] and int(r['slot']) in (1,3,4,7) and near_home((r['x'],r['y']),.2) for r in frame['robots'])
                defense.update(t,dt,enemy_control=enemy_control,enemy_full=enemy_control and position['control']=='full',own_full=position['controller']==side and position['control']=='full',own_temporary=position['controller']==side and position['control']=='temporary',danger=danger,alive=bool(a['alive']),home_goal=near_home(physical,1.),home_arrival=near_home(own_position,.2),covered=covered,advance_goal=advance(physical))
                counts['duration_s']+=dt
                if a['alive']:
                    counts['alive_s']+=dt;cells.add(tuple(np.floor(canonical_xy(*own_position,side)).astype(int)))
                    gain=max(0.,b['damage']-a['damage']);near_supply=math.dist(own_position,(supply['x'],supply['y']))<=supply['radius']+.8
                    counts['supply_time_s']+=dt*near_supply;counts['supply_damage']+=gain*near_supply
                    speed=math.hypot(a['vx'],a['vy']);moving=any(math.hypot(r.get('vx',0),r.get('vy',0))>.2 and math.dist(own_position,(r['x'],r['y']))<=10 for r in ground)
                    if speed>.2 and moving:counts['moving_engagement_s']+=dt;counts['moving_engagement_damage']+=gain
                    if goal is not None:
                        goal_cells.add(tuple(np.floor(goal).astype(int)));area='supply' if math.dist(physical,(supply['x'],supply['y']))<=supply['radius']+1 else 'home' if near_home(physical,1.) else 'advance' if advance(physical) else 'other'
                        areas[area]+=dt
                    else:areas['no_goal']+=dt
                if fresh:
                    trace.write(json.dumps(dict(time=t,position=list(canonical_xy(*own_position,side)),raw_goal=actor.command.raw.tolist(),goal=None if goal is None else np.asarray(goal).tolist(),hp=a['hp'],alive=a['alive'],ammo=a['ammo'],damage=a['damage'],boundary=actor.command.last,own_outpost_control=position,enemy_ground=[dict(slot=r['slot'],xy=list(canonical_xy(r['x'],r['y'],side))) for r in ground]),allow_nan=False)+'\n')
        m=metrics(history);m.update(defense.finish());m.update(dict(counts));m.update({k:float(v)/max(1,actor.counts['active_decisions']) for k,v in actor.counts.items() if k in ('raw_invalid','projected','unresolved','effective_invalid')})
        m.update(win=float(match.winner==side),visited_metre_cells=len(cells),goal_metre_cells=len(goal_cells),inference_p99_ms=float(np.percentile(actor.times,99)) if actor.times else None)
        row=dict(**job,metrics=m,goal_time_s=dict(areas),decision_counts=dict(actor.counts),wall_s=time.monotonic()-wall,engine_hash=after['engine_hash'],rules_hash=after['rules_hash'],fingerprint=signature,duration_s=match.time)
        (folder/(name+'.jsonl.gz.tmp')).replace(folder/(name+'.jsonl.gz'));write(folder/(name+'.json'),row);return row
    finally:match.close()


def summarize(rows,out):
    groups={}
    keys=['damage_dealt','deaths','win','own_full_fraction','enemy_control_fraction','alive_time_s','raw_invalid','unresolved','effective_invalid','supply_time_s','supply_damage','moving_engagement_damage','stuck_cmd_s']
    for label,group in [('all',rows),('common_first_seed',[r for r in rows if r['seed']==min(x['seed'] for x in rows)])]:
        groups[label]={}
        for policy in ['original','v3','candidate']:
            selected=[r for r in group if r['policy']==policy]
            if selected:groups[label][policy]=dict(n=len(selected),means={k:float(np.mean([r['metrics'].get(k,0) for r in selected])) for k in keys})
    write(Path(out)/'summary.json',dict(groups=groups,complete=len(rows)==50,notes=['Primary original versus V3 uses 20 paired conditions; candidate comparisons use the 10 common first-seed conditions only.','Native 420-second matches, normal spawns/ammunition/all robots, no artificial 5m shooting limit.','Actor inputs remain protocol-only; native teammate/opponent/navigation/weapon logic retains Arena local observations.','Response/arrival near actual home-zone polygons is a geometry proxy; control outcomes come from the engine.','Only two scenario seeds per opponent and five opponent styles: a pilot, not deployment qualification.']))


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args();c=json.loads((ROOT/a.config).read_text());out=ROOT/c['output'];out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    deps=[Path(__file__).resolve(),Path(c['baseline']),Path(c['app'])/'config/rules.json',Path(c['app'])/'simulation/target/release/rmuc-sim',Path(c['app'])/'rmuc_arena/sdk.py',*map(Path,c['opponents'].values()),*map(Path,c['checkpoints'].values())]
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in deps};signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    manifest=dict(config=c,hashes=hashes,fingerprint=signature,total=50,allocation=dict(Counter(j['policy'] for j in build_jobs(c))))
    if (out/'manifest.json').exists():
        if not a.resume or json.loads((out/'manifest.json').read_text())!=manifest:raise ValueError('Existing output or resume source mismatch')
    else:write(out/'manifest.json',manifest)
    jobs=build_jobs(c);rows=[]
    if a.smoke:
        for policy in ['original','v3','candidate']:
            j={**jobs[0],'policy':policy};r=run_one(c,j,out/'smoke',signature,duration=3);print('SMOKE',policy,r['metrics']['damage_dealt'],flush=True)
        return
    pending=[]
    for j in jobs:
        f=out/j['opponent']/j['side']/f"{j['policy']}-{j['seed']}.json"
        if f.exists():
            r=json.loads(f.read_text());assert r['fingerprint']==signature;rows.append(r)
        else:pending.append(j)
    def save(status):
        write(out/'results.json',rows);write(out/'progress.json',dict(status=status,completed=len(rows),total=50,by_policy=dict(Counter(r['policy'] for r in rows)),workers=c['workers'],updated=time.time()))
    save('running');started=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=c['workers'],mp_context=mp.get_context('spawn')) as pool:
            fs=[pool.submit(run_one,c,j,str(out),signature) for j in pending]
            for f in as_completed(fs):
                r=f.result();rows.append(r);save('running');print(json.dumps(dict(completed=len(rows),total=50,policy=r['policy'],opponent=r['opponent'],side=r['side'],damage=r['metrics']['damage_dealt'],deaths=r['metrics']['deaths'],wall_s=r['wall_s'],elapsed=time.monotonic()-started)),flush=True)
        save('complete');summarize(rows,out)
    except BaseException:save('failed');raise

if __name__=='__main__':main()
