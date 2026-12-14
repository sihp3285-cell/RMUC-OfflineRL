"""420 s full matches with opponents and shooting for the three station versions.

A 8192+repair stability : StableController, ppo8192 recovery network + rules.
B distance band rule    : near/mid direct coordinate, far ppo8192 network.
C selector + experts    : frozen predictor picks one of five arms per transit decision.

All three run the identical harness (ReadinessArena + reference radar link profile +
goal-contract executor), so the only difference under test is the station arbitration.
B and C keep the same guard/progress layer as A on purpose: the index describes them
only as arm-selection variants and provides no independent full-match entry of their own.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import time
import traceback
from unittest.mock import patch

import numpy as np
import torch

from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_recovery.env import distance
from rm_rl.goal_contract7.model import load as load_goal
from rm_rl.goal_contract7.navigation import Planner, install_executor
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.radar_stability.policy import StableController
from rm_rl.waypoint.radar import RadarConfig
from scripts.arena.benchmark_radar_baseline import read
from scripts.arena.validate_radar_stability import ReadinessArena
from scripts.station_experiment import selector
from scripts.station_experiment.cases import ARMS, BANDS, FEATURES, WIDTH, band, sha

CONFIG = ROOT / 'configs/radar/recovery_supervisor7_v1.json'
SELECTION = ROOT / 'rm_runs/station_branches_20261212_v1'
VERSIONS = ('A_stable8192', 'B_distance_rule', 'C_selector')
DATA_SCOPES = {
    'quadrant_cells': 'occupied city cells measured for the whole match',
    'supply_zone_xy': 'physical position when the sentry entered its own supply zone',
    'distance_histogram': 'distance from the sentry to its own supply zone centre',
}
HORIZON = 420
CONDITIONS = (
    dict(opponent='opus_assault', seed=11651010),
    dict(opponent='trident', seed=11652020),
    dict(opponent='gemini38_2027_hunter', seed=11653030),
)
SIDES = ('red', 'blue')


def public_features(p, goal, planner, zone, prior):
    if not FEATURES == ("x", "y", "dx", "dy", "distance", "safe_start", "direct_path", "route_found",
                        "route_length", "first_dx", "first_dy", "height", "prior_goal"):
        raise ValueError('feature order changed')
    route = planner.route(p, goal)
    length = 0. if not route else sum(math.dist(a, b) for a, b in zip(route, route[1:]))
    hint = planner.waypoint(p, goal) if route else None
    step = (0., 0.) if hint is None else np.subtract(hint, p)
    return list(map(float, (p[0] / 28, p[1] / 15, (goal[0] - p[0]) / 28, (goal[1] - p[1]) / 15,
                            distance(p, zone) / 15, planner.safe.valid(p), planner.segment(p, goal),
                            bool(route), length / 32, step[0] / 2, step[1] / 2, planner.guard.height(p), prior)))


class Meter:
    """Per-match counter of policy forwards, decisions and wall time."""

    def __init__(self):
        self.calls = Counter(); self.ns = Counter(); self.decisions = 0
        self.latency_ms = []; self.sources = Counter(); self.arms = Counter(); self.bands = Counter()
        self.predict_ns = []

    def merge(self):
        def stats(values):
            if not values:
                return dict(n=0)
            a = np.asarray(values)
            return dict(n=len(a), mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                        p95=float(np.percentile(a, 95)), max=float(a.max()), sum=float(a.sum()))
        return dict(decisions=self.decisions, forward_calls=dict(self.calls),
                    forward_ms={k: v / 1e6 for k, v in self.ns.items()},
                    forward_latency_ms=stats(self.latency_ms), predict_latency_ms=stats(self.predict_ns),
                    action_source=dict(self.sources), arms=dict(self.arms), bands=dict(self.bands))


class Timed:
    def __init__(self, model, meter, name):
        self.model = model; self.meter = meter; self.name = name; self.hidden = model.hidden

    def __call__(self, *args, **kwargs):
        start = time.perf_counter_ns()
        out = self.model(*args, **kwargs)
        elapsed = time.perf_counter_ns() - start
        self.meter.calls[self.name] += 1; self.meter.ns[self.name] += elapsed
        self.meter.latency_ms.append(elapsed / 1e6)
        return out


def supply_zone(env):
    # Decision inputs are canonical (red-perspective) coordinates: SupplyTask and
    # Planner both use red_* zones, so the mirrored blue supply is red_supply here.
    return next(z for z in env.guard.arena['zones'] if z['id'] == 'red_supply')


class Station(StableController):
    """Frozen 8192+repair stability guard; subclasses only replace the station arm."""

    version = 'A_stable8192'

    def __init__(self, config, return_enabled=True, route_enabled=True):
        super().__init__(config, return_enabled, route_enabled)
        self.meter = Meter()
        self.models = {k: Timed(v, self.meter, k) for k, v in self.models.items()}
        self.h = {k: torch.zeros(1, m.hidden) for k, m in self.models.items()}
        self.audit_rows = []

    # ---- shared helpers -------------------------------------------------
    def legal(self, env, origin, candidate):
        candidate = np.asarray(candidate, np.float32)
        return bool(np.all(np.isfinite(candidate))) and env.planner.safe.valid(candidate) \
            and env.planner.segment(origin, candidate)

    def route_hint(self, env, origin, goal):
        hint = env.planner.waypoint(origin, goal)
        return np.asarray(goal if hint is None else hint, np.float32)

    def substitute(self, env, row, goal, origin, task):
        return goal

    def predict(self, env, row, defense_goal=None):
        start = time.perf_counter_ns()
        goal = super().predict(env, row, defense_goal)
        self.meter.predict_ns.append((time.perf_counter_ns() - start) / 1e6)
        if not row.get('decision_active'):
            return goal
        self.meter.decisions += 1
        self.meter.sources[self.action_source] += 1
        # Only the plain network transit decision is replaced; rules, holds,
        # withheld coordinates and guard rejections pass through untouched.
        if goal is None or self.action_source != 'recovery_network' or self.mode != 'recovery':
            return goal
        task = self.task
        if getattr(task, 'goal', None) is None:
            return goal
        origin = localization(row['obs'][:334])
        if origin is None:
            return goal
        return self.substitute(env, row, goal, origin, task)


class StationB(Station):
    version = 'B_distance_rule'

    def substitute(self, env, row, goal, origin, task):
        goal_xy = np.asarray(task.goal, np.float32)
        d = float(np.linalg.norm(origin - goal_xy))
        name = band(d)
        self.meter.bands[name] += 1
        if name == 'far':
            self.meter.arms['ppo8192'] += 1
            return goal
        self.meter.arms['direct'] += 1
        candidate = goal_xy
        self.audit_rows.append(dict(time=float(env.frame['time']), band=name, distance_m=d,
                                    arm='direct', goal=list(map(float, candidate))))
        return candidate if self.legal(env, origin, candidate) else goal


class StationC(Station):
    version = 'C_selector'

    def __init__(self, config, return_enabled=True, route_enabled=True):
        super().__init__(config, return_enabled, route_enabled)
        self.selector = load_selector()
        self.models['wide256'] = Timed(load_goal(WIDTH / 'tuned256.pt')[0], self.meter, 'wide256')
        self.h['wide256'] = torch.zeros(1, self.models['wide256'].hidden)
        self.checked = False

    def substitute(self, env, row, goal, origin, task):
        zone = supply_zone(env)
        features = public_features(origin, np.asarray(task.goal, np.float32), env.planner, zone, bool(row['obs'][320]))
        scores = selector_scores(self.selector, features)
        if not self.checked:
            reference = selector.predict(SELECTION, self.selector['selection'], np.asarray([features], np.float32))
            if not np.allclose(reference, scores, atol=1e-6):
                raise AssertionError('selector score mismatch against frozen selector.predict')
            self.checked = True
        arm = ARMS[int(selector.choices(scores)[0])]
        self.meter.arms[arm] += 1
        entry = dict(time=float(env.frame['time']), arm=arm, distance_m=distance(origin, zone),
                     scores=[float(v) for v in scores[0].ravel()])
        if arm == 'ppo8192':
            self.audit_rows.append(entry)
            return goal
        if arm in ('route', 'hybrid'):
            # hybrid is route first and the near-field network inside 4 m, as frozen in collect.Proposal.
            if arm == 'hybrid' and distance(origin, zone) < 4.:
                entry['driver'] = 'ppo8192_near'
                self.audit_rows.append(entry)
                return goal
            candidate = self.route_hint(env, origin, task.goal)
            entry['driver'] = 'route'
            self.audit_rows.append(entry)
            return candidate if self.legal(env, origin, candidate) else goal
        if arm == 'direct':
            entry['driver'] = 'direct'
            self.audit_rows.append(entry)
            candidate = np.asarray(task.goal, np.float32)
            return candidate if self.legal(env, origin, candidate) else goal
        with torch.no_grad():
            inp = np.concatenate([row['obs'][:334], task.vector()]).astype(np.float32)
            dist, _, self.h['wide256'] = self.models['wide256'](torch.from_numpy(inp)[None, None], self.h['wide256'])
        candidate = decode(dist.mean[0, 0].numpy(), inp)
        entry['driver'] = 'wide256'
        self.audit_rows.append(entry)
        if candidate is None or not self.legal(env, origin, candidate):
            return goal
        return candidate


def load_selector():
    selection = read(SELECTION / 'selection.json')
    if sha(SELECTION / 'predictor.pt') != selection['model_sha256']:
        raise ValueError('Changed predictor')
    payload = torch.load(SELECTION / 'predictor.pt', map_location='cpu', weights_only=True)
    net = selector.model(len(payload['features']), len(payload['arms']))
    return dict(selection=selection, payload=payload, net=net)


def selector_scores(cache, features):
    payload, net = cache['payload'], cache['net']
    x = selector.normalize(torch.as_tensor(np.asarray([features], np.float32)), payload['mean'], payload['std'])
    out = []
    with torch.inference_mode():
        for state in payload['states']:
            net.load_state_dict(state)
            out.append(net(x).sigmoid().numpy())
    return np.mean(out, axis=0)


CONTROLLERS = dict(A_stable8192=Station, B_distance_rule=StationB, C_selector=StationC)


def config(version, out):
    c = read(CONFIG)
    if c['schema'] != 'radar27-recovery-supervisor7-v1':
        raise ValueError('Unexpected supervisor schema')
    c['output'] = str(out)
    return c


def signature(c, version, links):
    hashes = {str(path): sha(path) for path in
              [Path(__file__).resolve(), CONFIG, SELECTION / 'selection.json', SELECTION / 'predictor.pt',
               WIDTH / 'tuned256.pt', *sorted((ROOT / 'rm_rl/radar_stability').glob('*.py')),
               *sorted((ROOT / 'rm_rl/recovery_supervisor7').glob('*.py')),
               *sorted((ROOT / 'rm_rl/radar_resilience').glob('*.py')),
               *sorted((ROOT / 'scripts/station_experiment').glob('*.py'))]}
    body = dict(config=c, version=version, links=links, hashes=hashes, horizon=HORIZON)
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def attach(env, c):
    env.planner = Planner(env.guard, env.side, c['lineup']['7'])
    env.execution_counts = Counter()
    install_executor(env)


def one(c, version, job, sig, horizon=HORIZON):
    torch.set_num_threads(1)
    random.seed(job['seed']); np.random.seed(job['seed']); torch.manual_seed(0)
    root = Path(c['output']) / 'games' / version / f"{job['opponent']}-{job['seed']}-{job['side']}"
    root.mkdir(parents=True, exist_ok=True)
    identity = dict(signature=sig, job=job, version=version, horizon=horizon,
                    controller=CONTROLLERS[version].__name__)
    if (root / 'result.json').exists() and (root / 'trace.jsonl.gz').exists():
        result = json.loads((root / 'result.json').read_text())
        if result['identity'] != identity or digest(root / 'trace.jsonl.gz') != result['trace_sha256']:
            raise ValueError('Changed match cache')
        return result
    links = {name: dict(latency=link.latency, jitter=link.jitter, loss=link.loss,
                        active_at=link.active_at, outages=[list(o) for o in link.outages])
             for name, link in scenario('reference').items()}
    policies = []

    def adapter(sensor, side, seed):
        return LinkAdapter(sensor, side, seed, links=scenario('reference'))

    def controller(local, return_enabled, route_enabled):
        item = CONTROLLERS[version](local, True, True)
        policies.append(item)
        return item

    env = None
    start = time.monotonic()
    try:
        with patch.object(arena_env, 'ProtocolAdapter', adapter), \
                patch.object(arena_env, 'Env', ReadinessArena):
            env = ReadinessArena(c)
            row = env.reset(job['seed'], job['side'], 'full', family='full',
                            opponent=job['opponent'], teammate=c['baseline'], horizon=horizon)
            policy = controller(c, True, True)
            attach(env, c)
            env.keep_native_trace = True
            opening = time.monotonic()
            with gzip.open(root / 'trace.jsonl.gz.tmp', 'wt', compresslevel=1) as f:
                while True:
                    before = float(env.frame['time'])
                    goal = policy.predict(env, row)
                    decision = dict(time=before, mode=policy.mode, supervision=policy.audit(),
                                    task=policy.task.audit() if policy.task else None,
                                    action_source=policy.action_source,
                                    output_mode=getattr(policy, 'output_mode', None),
                                    link_mode=getattr(policy, 'link_mode', None),
                                    motion_progress=getattr(policy, 'progress', None) and policy.progress.state)
                    row = env.step(goal, trace=True)
                    row['trace']['decision'] = decision
                    for key in ('route_unavailable', 'task_failed', 'local_replan', 'local_replan_exhausted'):
                        env.execution_counts[key] += bool(env.command.last.get(key))
                    f.write(json.dumps(row['trace'], allow_nan=False) + '\n')
                    if env.steps % 20 == 0 or row['done']:
                        f.flush()
                        write(root / 'live.json', dict(game=job, version=version, game_time_s=env.frame['time'] - env.start,
                                                       steps=env.steps, mode=policy.mode, wall_s=time.monotonic() - start))
                    if row['done']:
                        break
            if horizon == HORIZON and not row['episode']['finished']:
                raise AssertionError('Truncated full match')
            (root / 'trace.jsonl.gz.tmp').replace(root / 'trace.jsonl.gz')
        metrics = row['episode']
        result = dict(identity=identity, job=job, version=version, metrics=metrics,
                      meter=policy.meter.merge(), audit_rows=policy.audit_rows[:2000],
                      events=policy.events, mode_switches=policy.switches,
                      execution_counts=dict(env.execution_counts), decisions=env.steps,
                      game_time_s=metrics['duration_s'], wall_s=time.monotonic() - start,
                      startup_wall_s=opening - start, trace_sha256=digest(root / 'trace.jsonl.gz'),
                      is_complete_game=bool(metrics['finished']), engine_hash=metrics['engine_hash'], rules_hash=metrics['rules_hash'],
                      trace=str(root / 'trace.jsonl.gz'))
        write(root / 'result.json', result)
        return result
    except BaseException:
        write(root / 'failure.json', dict(error=traceback.format_exc(), version=version, job=job))
        raise
    finally:
        if env is not None:
            env.close()


def jobs_for(versions, seeds=None):
    out = []
    for version in versions:
        for cond in CONDITIONS:
            if seeds is not None and cond['seed'] not in seeds:
                continue
            for side in SIDES:
                out.append((version, dict(opponent=cond['opponent'], seed=cond['seed'], side=side)))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--versions', nargs='+', default=list(VERSIONS), choices=list(VERSIONS))
    parser.add_argument('--workers', type=int, default=5)
    parser.add_argument('--horizon', type=int, default=HORIZON)
    parser.add_argument('--seeds', nargs='*', type=int)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    c = config(args.versions[0], out)
    links = {name: dict(latency=link.latency, jitter=link.jitter, loss=link.loss,
                        active_at=link.active_at, outages=[list(o) for o in link.outages])
             for name, link in scenario('reference').items()}
    work = jobs_for(args.versions, args.seeds)
    plan = dict(schema='station-fullmatch-20261212-v1', versions=list(args.versions), horizon=args.horizon,
                conditions=[dict(**j) for _, j in work], workers=args.workers, link_profile='reference',
                engine='ReadinessArena', executor='goal_contract', shooting=True,
                opponents=sorted({j['opponent'] for _, j in work}), selector=str(SELECTION))
    write(out / 'plan.json', plan)
    rows, failures = [], []
    print(json.dumps(dict(planned=len(work), versions=list(args.versions), workers=args.workers), ensure_ascii=False))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
        futures = {}
        for version, job in work:
            local = config(version, out)
            futures[pool.submit(one, local, version, job, signature(local, version, links), args.horizon)] = (version, job)
        for future in as_completed(futures):
            version, job = futures[future]
            try:
                row = future.result()
                rows.append(row)
                write(out / 'results.json', rows)
                print(json.dumps(dict(done=len(rows), of=len(work), version=version, opponent=job['opponent'],
                                      side=job['side'], win=row['metrics']['win'],
                                      damage=row['metrics']['damage_dealt'],
                                      wall_s=round(row['wall_s'], 1)), ensure_ascii=False), flush=True)
            except BaseException:
                failure = dict(version=version, job=job, error=traceback.format_exc())
                failures.append(failure)
                write(out / 'failures.json', failures)
                print(json.dumps(dict(failed=version, opponent=job['opponent'], side=job['side']), ensure_ascii=False), flush=True)
    if failures:
        raise SystemExit(f'{len(failures)} match(es) failed; see failures.json')
    write(out / 'complete.json', dict(n=len(rows), versions=list(args.versions), failures=0,
                                      horizon=args.horizon, wall_s=sum(r['wall_s'] for r in rows)))
    print(json.dumps(dict(complete=len(rows)), ensure_ascii=False))


if __name__ == '__main__':
    main()
