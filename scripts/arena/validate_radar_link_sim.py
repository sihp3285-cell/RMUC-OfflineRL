"""Exercise asymmetric link failures with the frozen 8192+repair coordinate policy."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from statistics import fmean
from unittest.mock import patch

from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import digest, write
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.radar_link_sim.profiles import PROFILES, scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.recovery_supervisor7 import run as native
from rm_rl.waypoint.protocol27 import value
from rm_rl.waypoint.radar import RadarConfig
from scripts.arena.benchmark_radar_baseline import (
    Dispatcher, NativeRun, REFERENCE, configure, read, signal_frame,
)

def replay(config, profile, side, output):
    signals = scenario(profile)
    adapter = LinkAdapter(RadarConfig(**config['sensor']), side, 24112467, links=signals)
    physical = NativeRun(config, side, (5.1, 11.8), seed=24112467, duration=95)
    try:
        arena = physical.match.arena
        frame = physical.frame
    finally:
        physical.match.close()
    dispatcher = Dispatcher(config, side, arena)
    rows = []
    for tick in range(80*20):
        now = tick / 20
        hp = 100 if 8. <= now < 50. else 400.
        features = adapter.observe(signal_frame(frame, side, hp, 180, now=now))
        if tick % 20 != 8:
            continue
        active, located, _, goal, legal, boundary = dispatcher.decision(features, now)
        rows.append(dict(time_s=now, self_xy_valid=located,
                         ally_hp_valid=value(features, 'ally.7.hp') is not None,
                         allowance_valid=value(features, 'ally.7.allowance') is not None,
                         clock_valid=value(features, 'remaining_s') is not None,
                         enemy_xy_valid=value(features, 'enemy.7.x') is not None and
                                        value(features, 'enemy.7.y') is not None,
                         enemy_hp_valid=value(features, 'enemy.7.hp') is not None,
                         active=active, branch=dispatcher.policy.action_source,
                         goal=None if goal is None else list(map(float,goal)),
                         legal=bool(legal), rejected_route=bool(boundary.get('route_unavailable'))))
    def count(name):
        return sum(bool(r[name]) for r in rows)

    def first(name):
        return next((r['time_s'] for r in rows if r[name]), None)

    assert all(r['legal'] and (r['self_xy_valid'] or r['goal'] is None) for r in rows)
    for r in rows:
        if profile in ('wireless_start_30s','combined') and r['time_s'] < 30.:
            assert not r['enemy_xy_valid'] and not r['enemy_hp_valid']
    stats=adapter.audit()
    assert stats['max_0x0301_frames_per_s']<=30 and stats['max_0x0301_user_bytes']<=112
    result=dict(profile=profile,side=side,decisions=len(rows),first_enemy_decision_s=first('enemy_xy_valid'),
                first_goal_s=first('goal'), self_xy_valid=count('self_xy_valid'),
                enemy_xy_valid=count('enemy_xy_valid'), ally_hp_valid=count('ally_hp_valid'),
                goals=count('goal'), illegal=sum(not r['legal'] for r in rows),
                no_location_goals=sum(r['goal'] is not None and not r['self_xy_valid'] for r in rows),
                first_30s_goals=sum(r['goal'] is not None for r in rows if r['time_s']<30.),
                route_rejections=count('rejected_route'), branches=dict(Counter(r['branch'] for r in rows)),
                transport=stats)
    write(output/f'{profile}-{side}.json',dict(summary=result,decisions=rows))
    return result


def full_case(config, job, profile, signature):
    captured=[]

    def make_adapter(sensor, side, seed):
        adapter=LinkAdapter(sensor, side, seed, links=scenario(profile))
        captured.append(adapter)
        return adapter

    def stock_attach(env, local):
        env.planner=Planner(env.guard,env.side,local['lineup']['7'])
        env.execution_counts=Counter()

    with patch.object(arena_env,'ProtocolAdapter',make_adapter), patch.object(native,'attach',stock_attach):
        row=native.one(config,job,'resources_return',signature)
    assert len(captured)==1
    assert row['metrics']['finished'] and row['is_complete_game']
    root=Path(config['output'])
    trace=root/'games/resources_return'/'{opponent}-{seed}-{side}'.format(**job)/'trace.jsonl.gz'
    assert row['trace_sha256']==digest(trace)
    with gzip.open(trace,'rt') as f:
        samples=list(map(json.loads,f))
    def seen(sample, team):
        obs = sample['received_fields']
        return obs[f'{team}.7.x']['valid'] and obs[f'{team}.7.y']['valid']

    goals = sum(r['goal'] is not None for r in samples)
    illegal = sum(bool((r['boundary'] or {}).get('effective_invalid')) for r in samples)
    # Each trace records the telemetry for the following decision. Reset
    # waits for valid self telemetry before the first decision.
    no_location_goals = sum(not seen(previous, 'ally') and current['goal'] is not None
                            for previous, current in zip(samples, samples[1:]))
    assert no_location_goals == illegal == 0
    return dict(row, profile=profile, transport=captured[0].audit(), goals=goals,
                no_location_goals=no_location_goals, illegal=illegal,
                telemetry_samples=len(samples),
                self_xy_valid=sum(seen(r, 'ally') for r in samples),
                enemy_xy_valid=sum(seen(r, 'enemy') for r in samples))


def run_full(config, out, workers):
    cases=[j for j in config['conditions'] if j['opponent']=='opus_guard']
    assert len(cases)==2
    hashes=read(REFERENCE/'manifest.json')['hashes']
    for p in [Path(__file__).resolve(),*Path('rm_rl/radar_link_sim').resolve().glob('*.py')]:
        hashes[str(p)]=digest(p)
    work=[]
    for profile in PROFILES:
        root=out/profile
        local=dict(config,output=str(root))
        identity=dict(profile={k:asdict(v) for k,v in scenario(profile).items()},config=local,hashes=hashes)
        signature=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
        write(root/'manifest.json',dict(hashes=hashes,signature=signature))
        work.extend((local,j,profile,signature) for j in cases)
    results=[]
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        jobs=[pool.submit(full_case,*item) for item in work]
        for future in as_completed(jobs):
            row=future.result()
            results.append(row)
            write(out/'full_partial.json',results)
            print('full',len(results),len(jobs),row['profile'],row['job']['side'],flush=True)
    controls = {r['job']['side']: r['metrics'] for r in results if r['profile'] == 'reference'}
    for row in results:
        reference = controls[row['job']['side']]
        assert all(row['metrics'][key] == reference[key] for key in
                   ('engine_hash', 'rules_hash', 'teammate', 'opponent', 'initial_hp'))
    summary={}
    for profile in PROFILES:
        group=[r for r in results if r['profile']==profile]
        assert len(group)==len(cases)
        metrics=[r['metrics'] for r in group]
        summary[profile]=dict(wins=int(sum(r['win'] for r in metrics)),
                              mean_damage=fmean(r['damage_dealt'] for r in metrics),
                              mean_enemy_control_pct=100*fmean(r['enemy_control_fraction'] for r in metrics),
                              mean_distance_m=fmean(r['path_length_m'] for r in metrics),
                              total_deaths=sum(r['deaths'] for r in metrics),
                              goals=sum(r['goals'] for r in group))
    write(out/'full.json',dict(summary=summary,rows=results))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=('replay','full','both'),default='both')
    parser.add_argument('--workers',type=int,default=8)
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    config=configure()
    write(out/'profiles.json', {k:{edge:asdict(link) for edge,link in scenario(k).items()} for k in PROFILES})
    if args.stage in ('replay','both'):
        rows=[replay(config,profile,side,out/'replays') for profile in PROFILES for side in ('red','blue')]
        write(out/'replay.json',rows)
        print('replay',len(rows),'done',flush=True)
    if args.stage in ('full','both'):
        run_full(config,out,args.workers)


if __name__=='__main__':
    main()
