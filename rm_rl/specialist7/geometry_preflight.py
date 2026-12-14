"""Real navigation escape from the archived kerb trap, paired red/blue."""
from collections import Counter
import argparse
import gzip
import json
from pathlib import Path
import numpy as np

from .runtime import ROOT
from .env import Env
from .boundary import Boundary
from rm_rl.continuous_tasks.common import Observations,write,digest
from rm_rl.continuous_tasks.objectives import Audit
from rm_rl.continuous.env import sentry
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig,canonical_xy
from rm_rl.continuous_scratch.boundary import localization


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args()
    c=json.loads((ROOT/'configs/radar/specialists7_v1.json').read_text());out=Path(a.out).resolve();out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'rm_runs/radar27_chase7_full100_v1/matches/030_new_chase/trace.jsonl.gz'
    with gzip.open(source,'rt') as f:requests=[json.loads(x)['raw_goal'] for x in f if 56.3<=json.loads(x)['time']<66.3]
    results=[]
    for index,origin in enumerate(([9.255,.438],[9.35,.44],[10.4,.44],[11.05,.44])):
        for side in ('red','blue'):
            env=Env(c)
            try:
                env.reset(8407000+index,side,'full',family='full',opponent='trident',teammate=c['baseline'],horizon=5)
                from rmuc_arena.models import mirrored_lineups
                xy=canonical_xy(*origin,side)
                robots={f'{team}-{slot}':dict(ammo=0) for team in ('red','blue') for slot in (1,3,4,6,7)}
                robots[side+'-7'].update(x=xy[0],y=xy[1],heading=0.,aim=0.)
                env.match.reset(seed=8407000+index,duration=420,map_name='rmuc2027',lineups=mirrored_lineups(c['lineup'],'2027'),training_scenario={'robots':robots})
                env.frame=env.match.snapshot();env.sensor=ProtocolAdapter(RadarConfig(**c['sensor']),side,8407000+index)
                env.features=env.sensor.observe(env.frame)
                while localization(env.features) is None:
                    env.match.step({});env.frame=env.match.snapshot();env.features=env.sensor.observe(env.frame)
                env.transport=Observations(env.match,[(side,[7]),(side,[1,3,4,6]),(env.other,[1,3,4,6,7])])
                env.ally.act=lambda obs,state:({},state);env.enemy.act=lambda obs,state:({},state)
                env.command=Boundary(c['hysteresis'],c['boundary']);env.start=env.frame['time'];env.audit=Audit(env.frame,side,env.match.arena,env.start)
                env.last_active=False;env.goal=None;env.states=[None,None,None];env.steps=0
                rows=[]
                for goal in requests[:5]:
                    row=env.step(goal,trace=True);rows.append(row['trace'])
                r=sentry(env.frame,side);position=canonical_xy(r['x'],r['y'],side)
                result=dict(origin=origin,side=side,end=list(position),safe=env.guard.valid(position),
                            safe_last_two_decisions=all(env.guard.valid(np.array(r['position'])) for r in rows[-2:]),
                            initially_unsafe=not env.guard.valid(np.array(origin)),progress_m=float(np.linalg.norm(np.array(position)-origin)),trace=rows)
                results.append(result)
            finally:env.close()
    # Leaving the forbidden footprint and remaining outside is the objective;
    # a nearby start can escape safely in less than an arbitrary .2m travel.
    passed=all(r['initially_unsafe'] and r['safe'] and r['safe_last_two_decisions'] for r in results)
    write(out/'receipt.json',dict(passed=passed,episodes=8,duration_s=5,source_trace_sha256=digest(source),results=results,
        note='Real native navigation with received telemetry; old bad goals replayed, no learned-policy performance claim.'))
    print(json.dumps(dict(passed=passed,episodes=8,ends=[r['end'] for r in results])),flush=True)
    if not passed:raise RuntimeError('Actual kerb escape gate failed')


if __name__=='__main__':main()
