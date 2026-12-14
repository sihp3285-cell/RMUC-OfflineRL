"""24 frozen-original drills: twelve new layouts, paired red/blue.

Both exercise robots have a 7 m target-centre gate and cannot attack aircraft.
This is a diagnostic, not a full-match ranking or a training curriculum gate.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from rm_rl.continuous_tasks.common import digest, fingerprint, write
from rm_rl.continuous_scratch.train import load_model
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_scratch.env import Env as ScratchEnv
from rm_rl.waypoint import protocol27 as protocol
from rm_rl.waypoint.teachers import StrategyRunner
from scripts.arena.quick_moving_combat import CombatEnv
from scripts.arena.range_gate import install


class ChaseEnv(CombatEnv):
    def __init__(self, c, layout):
        super().__init__(c, layout)
        # Discard CombatEnv's historical artificial 5 m wrapper.
        self.low = StrategyRunner(c['executor'], str(Path(c['app']) / 'rmuc_arena')).module
        self.fire_audit = install(self.low, None, 'capped7', allow_drones=False)

    def observe_protocol(self):
        f = super().observe_protocol()
        # A scripted radar-packet outage, never an oracle feature. Local camera
        # detection and delayed self telemetry continue to use native behaviour.
        if self.layout['family'] == 'reacquire' and any(a <= self.frame['time'] < b for a, b in ((7., 10.), (17., 20.))):
            for name, index in protocol.FIELD_INDEX.items():
                if name.startswith('enemy.'):
                    f[3 * index:3 * index + 3] = (0., 0., 1.)
        return f


def layouts(c):
    probe = ScratchEnv(c)
    guard = probe.geometry
    result = []
    try:
        for family in ('turning', 'occlusion', 'reacquire'):
            for i in range(4):
                seed = 2100000 + len(result) * 101
                rng = np.random.default_rng(seed)
                for _ in range(30000):
                    start = rng.uniform([1., 1.], [27., 14.])
                    angle = rng.uniform(-math.pi, math.pi)
                    target = start + rng.uniform(8., 12.) * np.array([math.cos(angle), math.sin(angle)])
                    if not guard.drill_valid(start) or not guard.drill_valid(target):
                        continue
                    clear = guard.clear(start, target)
                    if (family == 'occlusion' and not clear) or (family != 'occlusion' and clear):
                        break
                else:
                    raise RuntimeError('Cannot sample a new chase layout')
                route = []
                pos = target.copy()
                for _ in range(8):
                    # Each target segment is checked for flat, clear geometry;
                    # the chaser may need native navigation around an obstacle.
                    nxt = guard.next_target(pos, start, rng)
                    if math.dist(nxt, pos) < .8:
                        nxt = target.copy()
                    route.append(nxt.tolist())
                    pos = nxt
                result.append(dict(seed=seed, family=family, pair=[start.tolist(), target.tolist()], route=route))
    finally:
        probe.close()
    return result


def run_one(c, layout, side, checkpoint, out, signature):
    torch.set_num_threads(1)
    random.seed(layout['seed']); np.random.seed(layout['seed']); torch.manual_seed(0)
    env = ChaseEnv(c, layout)
    model, _ = load_model(checkpoint)
    hidden = torch.zeros(1, model.hidden)
    path = Path(out) / f"{layout['family']}-{layout['seed']}-{side}.json"
    if path.exists():
        raise ValueError('Use a fresh diagnostic directory')
    try:
        row = env.reset(layout['seed'], side, 'combat')
        within = 0.; switches = 0; last = None
        with gzip.open(path.with_suffix('.jsonl.gz'), 'wt', compresslevel=1) as stream:
            while True:
                with torch.no_grad():
                    dist, _, hidden = model(torch.from_numpy(row['obs'])[None, None], hidden)
                goal = decode(dist.mean[0, 0].numpy(), row['obs'])
                row = env.step(goal, trace=True)
                if row['trace']['goal'] is not None:
                    switches += last is not None and math.dist(last, row['trace']['goal']) > .5
                    last = row['trace']['goal']
                within += float(math.dist(row['trace']['position'], row['trace']['target']) <= 7.)
                stream.write(json.dumps(row['trace'], allow_nan=False) + '\n')
                if row['done']:
                    break
        audit = dict(env.fire_audit)
        assert not audit.get('fire_over_7m', 0) and not audit.get('fire_requests.drone', 0)
        result = dict(layout=layout, side=side, metrics=row['episode'], fire_audit=audit,
                      within_7m_decision_samples=within, goal_switches=switches, fingerprint=signature)
        write(path, result)
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='rm_runs/radar27_chase7_diagnosis_v1')
    parser.add_argument('--workers', type=int, default=12)
    args = parser.parse_args()
    base = json.loads((ROOT / 'configs/radar/continuous_integrated_v1.json').read_text())
    c = json.loads((ROOT / 'configs/radar/continuous_scratch_repair_v2.json').read_text())
    c.update(horizon_s=60, continuous_target_path=True, weapon_reach_m=7.)
    out = (ROOT / args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        raise ValueError('Output exists; use a fresh directory')
    designs = layouts(c)
    source_signature, hashes = fingerprint(base)
    hashes[str(Path(__file__).resolve())] = digest(__file__)
    hashes[str(ROOT / 'scripts/arena/range_gate.py')] = digest(ROOT / 'scripts/arena/range_gate.py')
    hashes[str(ROOT / 'scripts/arena/quick_moving_combat.py')] = digest(ROOT / 'scripts/arena/quick_moving_combat.py')
    manifest = dict(schema='chase7-diagnosis-v1', config=c, layouts=designs, checkpoint=base['source'],
                    source_fingerprint=source_signature, hashes=hashes, total=24,
                    range_m=7., allow_drones=False, both_teams=True,
                    limitations=['12 layouts; red/blue are paired, not independent.',
                                 'Intermittent native exercise return fire (15% permission); not an equal full-match duel.',
                                 'Occlusion starts pass footprint checks but do not certify navigation; inspect failures.'])
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    manifest['fingerprint'] = signature; write(out / 'manifest.json', manifest)
    rows = []; started = time.monotonic()
    write(out / 'progress.json', dict(status='running', completed=0, total=24))
    try:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn')) as pool:
            futures = [pool.submit(run_one, c, design, side, base['source'], str(out), signature)
                       for design in designs for side in ('red', 'blue')]
            for future in as_completed(futures):
                row = future.result(); rows.append(row); write(out / 'results.json', rows)
                progress = dict(status='running', completed=len(rows), total=24, elapsed_s=time.monotonic() - started)
                write(out / 'progress.json', progress); print(json.dumps(progress), flush=True)
        summary = {}
        for family in ('all', 'turning', 'occlusion', 'reacquire'):
            group = [r for r in rows if family == 'all' or r['layout']['family'] == family]
            hits = [r['metrics']['first_damage_s'] for r in group if r['metrics']['first_damage_s'] is not None]
            summary[family] = dict(n=len(group), kills=sum(r['metrics']['target_dead'] for r in group),
                                   own_deaths=sum(r['metrics']['own_dead'] for r in group),
                                   mean_damage=statistics.mean(r['metrics']['target_damage'] for r in group),
                                   first_hit_n=len(hits), mean_first_hit_s=statistics.mean(hits) if hits else None,
                                   mean_damage_taken=statistics.mean(r['metrics']['damage_taken'] for r in group))
        summary['range_violations'] = sum(r['fire_audit'].get('fire_over_7m', 0) for r in rows)
        summary['aircraft_fire_requests'] = sum(r['fire_audit'].get('fire_requests.drone', 0) for r in rows)
        assert digest(base['source']) == hashes[base['source']]
        write(out / 'summary.json', summary)
        write(out / 'progress.json', dict(status='complete', completed=24, total=24, elapsed_s=time.monotonic() - started))
        print(json.dumps(summary, ensure_ascii=False), flush=True)
    except BaseException as exc:
        write(out / 'progress.json', dict(status='failed', completed=len(rows), total=24, error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
