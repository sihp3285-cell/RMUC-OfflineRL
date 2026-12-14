"""Held-out evaluation of deterministic continuous policies with replayable traces."""
import gzip
import hashlib
import json
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import numpy as np
import torch
from .env import CoordinateEnv
from .model import coordinates
from .runtime import write

_MODEL=None
_STATE=None


def initialize(checkpoint):
    global _MODEL,_STATE
    from .train import load_model
    torch.set_num_threads(1)
    _MODEL,_STATE=load_model(checkpoint)


def match(job):
    opponent,side,seed,out,checksum=job
    path=Path(out)/opponent/side/f'{seed}.json'
    if path.exists():
        row=json.loads(path.read_text())
        if row['checkpoint_sha256']!=checksum:raise ValueError('evaluation checkpoint mismatch')
        return row
    path.parent.mkdir(parents=True,exist_ok=True)
    env=CoordinateEnv(_STATE['config'])
    h=torch.zeros(1,_MODEL.hidden);inference=[]
    try:
        observation=env.reset(seed,side,opponent)
        with gzip.open(path.with_suffix('.jsonl.gz'),'wt') as trace:
            while True:
                begin=time.perf_counter()
                with torch.no_grad():
                    dist,_,h=_MODEL(torch.from_numpy(observation['obs'])[None,None],h)
                    latent=dist.sample(True)[0,0].numpy()
                inference.append((time.perf_counter()-begin)*1000)
                observation=env.step(coordinates(latent),trace=True)
                trace.write(json.dumps(observation['trace'],allow_nan=False)+'\n')
                if observation['done']:break
        row=observation['episode'];row.update(checkpoint_sha256=checksum,
            inference_ms_p50=float(np.percentile(inference,50)),inference_ms_p99=float(np.percentile(inference,99)))
        write(path,row)
        return row
    finally:env.close()


def evaluate(checkpoint,out,seeds,workers,log):
    state=torch.load(checkpoint,map_location='cpu',weights_only=False);c=state['config']
    checksum=hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    jobs=[(opp,side,c['eval_seed_start']+s,str(out),checksum)
          for opp in c['eval_opponents'] for s in range(seeds) for side in ('red','blue')]
    rows=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn'),initializer=initialize,initargs=(str(checkpoint),)) as pool:
        futures=[pool.submit(match,j) for j in jobs]
        for f in as_completed(futures):
            row=f.result();rows.append(row)
            log(dict(stage='evaluation',group=Path(out).name,completed=len(rows),total=len(jobs),
                     opponent=row['opponent'],seed=row['seed'],side=row['side'],damage=row['damage_dealt'],
                     outside_old_points_fraction=row['outside_old_points_fraction']))
            write(Path(out)/'progress.json',dict(completed=len(rows),total=len(jobs),status='complete' if len(rows)==len(jobs) else 'running'))
    write(Path(out)/'results.json',sorted(rows,key=lambda r:(r['opponent'],r['seed'],r['side'])))


METRICS=('damage_dealt','deaths','win','enemy_control_fraction','own_full_fraction','alive_s',
         'outside_old_points_fraction','invalid_fraction','near_goal_fraction','stationary_away_s',
         'visited_metre_cells','command_metre_cells','goal_switches','moving_engagement_damage',
         'moving_engagement_opportunity_s','inference_ms_p99')


def summarize(out):
    groups={};by_stage={}
    for name in ('warm','final'):
        path=Path(out)/f'evaluation_{name}'/'results.json'
        if not path.exists():continue
        rows=json.loads(path.read_text());by_stage[name]=rows
        for opp in ['all',*sorted(set(r['opponent'] for r in rows))]:
            selected=[r for r in rows if opp=='all' or r['opponent']==opp]
            groups[name+'|'+opp]=dict(n=len(selected),means={k:float(np.mean([r.get(k,0) for r in selected])) for k in METRICS})
    paired={}
    if 'warm' in by_stage and 'final' in by_stage:
        index={(r['opponent'],r['seed'],r['side']):r for r in by_stage['warm']}
        pairs=[(index[k],r) for r in by_stage['final'] if (k:=(r['opponent'],r['seed'],r['side'])) in index]
        paired=dict(n=len(pairs),final_minus_warm={k:float(np.mean([b.get(k,0)-a.get(k,0) for a,b in pairs])) for k in METRICS})
    return dict(groups=groups,paired=paired,
        limitations=['One training seed and a small pilot budget; not a deployment qualification.',
                     'Only three opponents and one teammate strategy in training.',
                     'Continuous off-anchor coordinates do not themselves prove tactical quality.',
                     'Moving engagement is not causal evidence of pursuit; inspect trajectories and moving-target tests.',
                     'Static geometry validation does not certify slope/posture traversal.',
                     'No target-hardware serial, navigation or shooting validation.'])
