"""Compare the coordinate guard with the frozen 8192+repair radar baseline."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.radar_link_sim.profiles import PROFILES, scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.radar_resilience.policy import GuardedController, apply_coordinate
from rm_rl.recovery_supervisor7 import run as native
from rm_rl.waypoint.protocol27 import value
from rm_rl.waypoint.radar import RadarConfig
from scripts.arena.benchmark_radar_baseline import Dispatcher, NativeRun, configure, read, signal_frame


PRIOR = ROOT / 'rm_runs/radar_link_sim_20261124'


class GuardedEnv(native.Env):
    def step(self, goal, trace=False):
        if goal is not None:
            return super().step(goal, trace)
        apply_coordinate(self, self.features, None, self.frame['time'])
        # The legacy Arena adapter expects a two-vector when own localization
        # is available. A withheld coordinate bypasses its waypoint filter.
        with patch.object(self.command, 'apply', return_value=None):
            return super().step(None, trace)


def replay(config, profile, side, out):
    sensor = LinkAdapter(RadarConfig(**config['sensor']), side, 24112467, links=scenario(profile))
    physical = NativeRun(config, side, (5.1, 11.8), seed=24112467, duration=95)
    try:
        dispatcher = Dispatcher(config, side, physical.match.arena)
        frame = physical.frame
    finally:
        physical.match.close()
    env = dispatcher.env
    env.guard = dispatcher.guard
    policy = GuardedController(config)
    rows = []
    active_before = False
    for tick in range(80 * 20):
        now = tick / 20
        hp = 100 if 8. <= now < 50. else 400.
        features = sensor.observe(signal_frame(frame, side, hp, 180, now=now))
        if tick % 20 != 8:
            continue
        position = localization(features)
        active = position is not None and value(features, 'ally.7.alive') != 0
        row = dict(obs=env.command.vector(features, now), decision_active=active,
                   rnn_reset=not active or not active_before)
        active_before = active
        env.frame['time'] = now
        raw = policy.predict(env, row)
        goal = apply_coordinate(env, features, raw, now)
        audit = policy.audit()
        assert goal is None or active and env.planner.safe.valid(goal)
        assert audit['link_mode'] != 'stop' or goal is None
        rows.append(dict(time_s=now, goal=None if goal is None else goal.tolist(),
                         self_xy_valid=position is not None, clock_valid=value(features, 'remaining_s') is not None,
                         enemy_xy_valid=value(features, 'enemy.7.x') is not None,
                         mode=audit['coordinate_mode'], reason=audit['link_reason'],
                         link_mode=audit['link_mode'], branch=audit['action_source']))
    write(out / 'replays' / f'{profile}-{side}.json', rows)
    prior = read(PRIOR / 'replay/replays' / f'{profile}-{side}.json')['decisions']
    assert [r['enemy_xy_valid'] for r in rows] == [r['enemy_xy_valid'] for r in prior]
    return dict(profile=profile, side=side, modes=dict(Counter(r['mode'] for r in rows)),
                coordinate_ticks=sum(r['goal'] is not None for r in rows),
                first_normal_s=next((r['time_s'] for r in rows if r['link_mode'] == 'normal'), None),
                first_coordinate_s=next((r['time_s'] for r in rows if r['goal'] is not None), None),
                previous_coordinate_ticks=sum(r['goal'] is not None for r in prior))


def trace_path(root, job):
    return root / 'games/resources_return' / '{opponent}-{seed}-{side}'.format(**job) / 'trace.jsonl.gz'


def full_case(config, job, profile, signature, defended):
    captured = []

    def make_sensor(sensor, side, seed):
        adapter = LinkAdapter(sensor, side, seed, links=scenario(profile))
        captured.append(adapter)
        return adapter

    def attach(env, local):
        env.planner = Planner(env.guard, env.side, local['lineup']['7'])
        env.execution_counts = Counter()

    with patch.object(arena_env, 'ProtocolAdapter', make_sensor), patch.object(native, 'attach', attach):
        if defended:
            with patch.object(native, 'Env', GuardedEnv), patch.object(native, 'Controller', GuardedController):
                row = native.one(config, job, 'resources_return', signature)
        else:
            row = native.one(config, job, 'resources_return', signature)
    trace = trace_path(Path(config['output']), job)
    assert row['is_complete_game'] and row['metrics']['finished'] and digest(trace) == row['trace_sha256']
    assert len(captured) == 1
    with gzip.open(trace, 'rt') as file:
        samples = [json.loads(line) for line in file]
    audits = [r['decision']['supervision'] for r in samples]
    assert all(a.get('link_mode') != 'stop' or r['goal'] is None for r, a in zip(samples, audits))
    assert all(not (r['boundary'] or {}).get('effective_invalid') for r in samples)
    for previous, current in zip(samples, samples[1:]):
        if current['goal'] is not None:
            assert all(previous['received_fields'][f'ally.7.{axis}']['valid'] for axis in ('x', 'y'))
    return dict(row, profile=profile, defended=defended, transport=captured[0].audit(),
                coordinate_modes=dict(Counter(a.get('coordinate_mode', 'original') for a in audits)),
                coordinate_ticks=sum(r['goal'] is not None for r in samples), trace=str(trace))


def runs(config, out, workers):
    prior = read(PRIOR / 'full/full.json')['rows']
    controls = {}
    for row in prior:
        profile, job = row['profile'], row['job']
        trace = trace_path(PRIOR / 'full' / profile, job)
        assert digest(trace) == row['trace_sha256'] and row['metrics']['finished']
        controls[(profile, job['opponent'], job['seed'], job['side'])] = dict(row, trace=str(trace))

    hashes = read(PRIOR / 'full/reference/manifest.json')['hashes']
    for p in [Path(__file__).resolve(), *(ROOT / 'rm_rl/radar_resilience').glob('*.py')]:
        hashes[str(p)] = digest(p)
    work = []
    for job in config['conditions']:
        is_guard = job['opponent'] == 'opus_guard'
        profiles = PROFILES if is_guard else ('reference', 'wireless_start_30s')
        for profile in profiles:
            for defended in ((True,) if is_guard else (False, True)):
                kind = 'guarded' if defended else 'control'
                root = out / kind / profile
                local = dict(config, output=str(root))
                identity = dict(config=local, profile={k: asdict(v) for k, v in scenario(profile).items()},
                                defended=defended, hashes=hashes)
                signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
                write(root / 'manifest.json', dict(hashes=hashes, signature=signature))
                work.append((local, job, profile, signature, defended))

    def key(row):
        j = row['job']
        return row['profile'], j['opponent'], j['seed'], j['side']

    candidates = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        futures = [pool.submit(full_case, *item) for item in work]
        for index, future in enumerate(as_completed(futures), 1):
            row = future.result()
            if row['defended']:
                candidates.append(row)
            else:
                controls[key(row)] = row
            write(out / 'partial.json', dict(guarded=candidates, controls=list(controls.values())))
            print(index, len(futures), row['profile'], row['job']['opponent'], row['job']['side'],
                  'guarded' if row['defended'] else 'control', flush=True)

    pairs = []
    for row in sorted(candidates, key=key):
        ref = controls[key(row)]
        if abs(row['metrics']['duration_s'] - ref['metrics']['duration_s']) < 1e-6:
            assert row['transport'] == ref['transport'], key(row)
        assert all(row['metrics'][k] == ref['metrics'][k] for k in
                   ('engine_hash', 'rules_hash', 'teammate', 'opponent', 'initial_hp'))
        pairs.append(dict(profile=row['profile'], job=row['job'], previous=ref, guarded=row))
    write(out / 'full.json', pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('replay', 'full', 'both'), default='both')
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = configure()
    if args.stage in ('replay', 'both'):
        items = [replay(config, profile, side, out) for profile in PROFILES for side in ('red', 'blue')]
        write(out / 'replay.json', items)
        print('replay', len(items), 'done', flush=True)
    if args.stage in ('full', 'both'):
        runs(config, out, args.workers)


if __name__ == '__main__':
    main()
