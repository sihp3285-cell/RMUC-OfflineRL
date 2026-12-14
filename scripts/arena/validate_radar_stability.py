"""Paired closed-loop verification for the radar timing and progress fixes."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from unittest.mock import patch

from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.radar_stability.policy import StableController
from rm_rl.radar_stability.schedule import DecisionSchedule
from rm_rl.recovery_supervisor7 import run as native
from scripts.arena.benchmark_radar_baseline import configure, read
from scripts.arena.validate_radar_resilience import GuardedEnv, trace_path


PRIOR = ROOT / 'rm_runs/radar_resilience_20261124/full'


def links_for(profile):
    if profile != 'blackout_cycles':
        return scenario(profile)
    intervals = ((18., 19.5), (58., 70.), (165., 215.), (335., 340.))
    return {key: replace(link, outages=intervals) for key, link in scenario('reference').items()}


class ReadinessArena(GuardedEnv):
    def reset(self, *args, **kwargs):
        row = super().reset(*args, **kwargs)
        start = self.frame['time']
        schedule = DecisionSchedule()
        while not schedule.due(self.features, self.frame['time']) and self.frame['time'] - start < 2.:
            previous = self.frame
            commands = self._commands()
            for _ in range(2):
                self.match.step(commands)
            self.frame = self.match.snapshot()
            self.features = self.sensor.observe(self.frame)
            self.audit.update(previous, self.frame, None, None)
        if self.frame['time'] != start:
            # The opening observation should have the same empty policy history
            # as the frozen baseline, even when the ready time is different.
            self.command.previous_xy = self.command.previous_t = None
            self.last_active = False
            row = self.observation()
        return row


def samples(path):
    with gzip.open(path, 'rt') as file:
        return [json.loads(line) for line in file]


def one(config, profile, job, variant, signature):
    sensors, policies = [], []

    def adapter(sensor, side, seed):
        sensor = LinkAdapter(sensor, side, seed, links=links_for(profile))
        sensors.append(sensor)
        return sensor

    def controller(local, return_enabled, route_enabled):
        item = StableController(local, return_enabled, route_enabled)
        policies.append(item)
        return item

    def attach(env, local):
        env.planner = Planner(env.guard, env.side, local['lineup']['7'])
        env.execution_counts = Counter()

    engine = ReadinessArena if variant == 'stable' else GuardedEnv
    with patch.object(arena_env, 'ProtocolAdapter', adapter), patch.object(native, 'attach', attach), \
            patch.object(native, 'Env', engine), patch.object(native, 'Controller', controller):
        result = native.one(config, job, 'resources_return', signature)
    path = trace_path(Path(config['output']), job)
    assert result['metrics']['finished'] and digest(path) == result['trace_sha256']
    rows = samples(path)
    assert all(not (r['boundary'] or {}).get('effective_invalid') for r in rows)
    assert all(r['goal'] is None for r in rows if r['decision']['supervision']['link_mode'] == 'stop')
    for previous, current in zip(rows, rows[1:]):
        assert current['decision']['time'] - previous['decision']['time'] >= 1. - 1e-6
        if current['goal'] is not None:
            assert all(previous['received_fields'][f'ally.7.{axis}']['valid'] for axis in ('x', 'y'))
    assert len(sensors) == len(policies) == 1
    clock = lambda row: row['decision']['time']
    return dict(result, variant=variant, profile=profile, trace=str(path),
                first_decision_s=clock(rows[0]),
                first_goal_s=next((clock(r) for r in rows if r['goal'] is not None), None),
                decision_modes=dict(Counter(r['decision']['supervision']['coordinate_mode'] for r in rows)),
                progress_events=policies[0].progress.events, transport=sensors[0].audit())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--exhaustion-only', action='store_true')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config = configure()
    hashes = read(PRIOR / 'guarded/reference/manifest.json')['hashes']
    for path in [Path(__file__).resolve(), *(ROOT / 'rm_rl/radar_stability').glob('*.py')]:
        hashes[str(path)] = digest(path)
    paired_profiles = ('reference', 'referee_delay', 'wireless_start_30s', 'sentry_relay_loss', 'combined')
    previous = [r for r in read(PRIOR / 'full.json') if r['profile'] in paired_profiles]
    red = next(p['job'] for p in previous if p['profile'] == 'referee_delay' and p['job']['side'] == 'red')
    if args.exhaustion_only:
        previous = [p for p in previous if p['profile'] == 'sentry_relay_loss' and p['job']['side'] == 'blue']
    for pair in previous:
        for label in ('previous', 'guarded'):
            row = pair[label]
            assert digest(row['trace']) == row['trace_sha256']
    specifications = [('stable', p['profile'], p['job']) for p in previous]
    specifications.append(('watchdog_only', 'referee_delay', red))
    if not args.exhaustion_only:
        specifications.append(('stable', 'blackout_cycles', red))
    work = []
    for variant, profile, job in specifications:
        local = dict(config, output=str(out / variant / profile))
        settings = {name: asdict(link) for name, link in links_for(profile).items()}
        signature = hashlib.sha256(json.dumps(dict(config=local, variant=variant, links=settings, hashes=hashes),
                                               sort_keys=True).encode()).hexdigest()
        write(Path(local['output']) / 'manifest.json', dict(signature=signature, hashes=hashes))
        work.append((local, profile, job, variant, signature))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        for future in as_completed([pool.submit(one, *job) for job in work]):
            row = future.result()
            results.append(row)
            write(out / 'partial.json', results)
            print(len(results), '/', len(work), row['variant'], row['profile'], row['job']['opponent'],
                  row['job']['side'], row['metrics']['damage_dealt'], flush=True)
    pairs = []
    for pair in previous:
        candidate = next(r for r in results if r['variant'] == 'stable' and r['profile'] == pair['profile']
                         and r['job'] == pair['job'])
        assert all(candidate['metrics'][k] == pair['previous']['metrics'][k] for k in
                   ('engine_hash', 'rules_hash', 'teammate', 'opponent', 'initial_hp'))
        pairs.append(dict(**pair, stable=candidate))
    write(out / 'results.json', dict(pairs=pairs, diagnostic=[r for r in results if
          r['variant'] != 'stable' or r['profile'] == 'blackout_cycles']))


if __name__ == '__main__':
    main()
