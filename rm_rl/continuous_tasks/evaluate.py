"""Paired, cached frozen-policy evaluation. Test data is never checkpoint selection."""
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
import torch
from rm_rl.continuous_scratch.train import load_model
from rm_rl.continuous_scratch.model import decode
from rm_rl.waypoint import protocol27 as protocol
from rm_rl.waypoint.multiteacher_v3_recovery import InputState, allowed_goal
from rm_rl.waypoint.goal_filter import GoalFilter
from rm_rl.waypoint.radar_sim import Predictor
from .common import write, digest
from .env import Env
from .scenarios import FAMILIES


def jobs(c, kind):
    rows = []
    if kind in ('dev_short', 'test_short'):
        n = 3 if kind == 'dev_short' else 8
        if c.get('smoke_test'): n = 1
        start = c['dev_seed_start'] if kind == 'dev_short' else c['test_seed_start']
        for family in FAMILIES:
            for i in range(n):
                for side in ('red', 'blue'):
                    # Same seeds across families are intentional, deficit/cover
                    # choices vary inside each paired family, not by policy.
                    opponent = c['training_opponents'][i % 3] if kind == 'dev_short' else list(c['opponents'])[i % 5]
                    rows.append(dict(family=family, seed=start + i, side=side,
                                     opponent=opponent, teammate=c['baseline'], horizon=3 if c.get('smoke_test') else 100))
    else:
        dev = kind == 'dev_full'
        start = c['dev_seed_start'] + 1000 if dev else c['test_seed_start'] + 1000
        names = c['training_opponents'] if dev else list(c['opponents'])
        if c.get('smoke_test'): names = names[:1]
        for opponent in names:
            for i in range(1 if c.get('smoke_test') else (2 if dev else 4)):
                for side in ('red', 'blue'):
                    rows.append(dict(family='full', seed=start + i, side=side, opponent=opponent,
                                     teammate=c['baseline'], horizon=3 if c.get('smoke_test') else 420))
        if not dev:
            # A different ally style from the alternative used during training.
            for opponent in ('opus_assault', 'trident'):
                for i in range(2):
                    for side in ('red', 'blue'):
                        rows.append(dict(family='full', seed=start + 100 + i, side=side,
                            opponent=opponent, teammate=c['opponents']['trident'], horizon=420))
    return rows


class Frozen:
    def __init__(self, c, label, checkpoint):
        self.label = label; self.times = []
        if label == 'v3':
            self.predictor = Predictor(checkpoint, 'radar27-multiteacher-v3-recovery-v2')
            self.input = InputState(); self.filter = GoalFilter(1., 2.)
        else:
            self.model, _ = load_model(checkpoint)
            self.hidden = torch.zeros(1, self.model.hidden)

    def predict(self, env, row):
        begin = time.perf_counter()
        if not row['decision_active']:
            if self.label == 'v3':
                self.input.update(env.features, env.frame['time']); self.filter.reset()
            else: self.hidden.zero_()
            return np.zeros(2, np.float32)
        if self.label == 'v3':
            v = self.input.update(env.features, env.frame['time'])
            p = self.predictor.predict(v)
            if self.filter.current is not None and not allowed_goal(self.filter.current, v): self.filter.reset()
            hp, mx, ammo = [protocol.value(env.features, 'ally.7.' + k) for k in ('hp', 'max_hp', 'allowance')]
            urgent = bool(np.allclose(p, self.predictor.supply_anchor) and
                          ((ammo is not None and ammo < 30) or (hp is not None and mx and hp / mx < .24)))
            goal = self.filter.update(p, env.frame['time'], urgent=urgent)
        else:
            if row['rnn_reset']: self.hidden.zero_()
            with torch.no_grad():
                d, _, self.hidden = self.model(torch.from_numpy(row['obs'])[None, None], self.hidden)
            goal = decode(d.mean[0, 0].numpy(), row['obs'])
        self.times.append((time.perf_counter() - begin) * 1000.)
        return goal


def run_one(c, job, label, checkpoint, path, signature, traces=False):
    path = Path(path)
    if path.exists():
        row = json.loads(path.read_text())
        if row['fingerprint'] != signature: raise ValueError('Cached evaluation source changed')
        return row
    torch.set_num_threads(1)
    local = dict(c)
    if label == 'v3':
        local['hysteresis'] = dict(deadband=0., confirm_s=0., min_hold_s=0., cluster_radius=1.)
    env = Env(local); frozen = Frozen(c, label, checkpoint)
    handle = None
    try:
        obs = env.reset(job['seed'], job['side'], 'full' if job['family'] == 'full' else 'skills', **{k: v for k, v in job.items() if k not in ('seed', 'side')})
        if traces:
            path.parent.mkdir(parents=True, exist_ok=True)
            handle = gzip.open(path.with_suffix('.jsonl.gz.tmp'), 'wt', compresslevel=1)
        while True:
            obs = env.step(frozen.predict(env, obs), trace=traces)
            if traces: handle.write(json.dumps(obs['trace'], allow_nan=False) + '\n')
            if obs['done']: break
        row = dict(job=job, policy=label, metrics=obs['episode'], fingerprint=signature,
                   checkpoint_sha256=digest(checkpoint), inference_p99_ms=float(np.percentile(frozen.times, 99)) if frozen.times else None)
        if handle:
            handle.close(); handle = None
            path.with_suffix('.jsonl.gz.tmp').replace(path.with_suffix('.jsonl.gz'))
        write(path, row); return row
    finally:
        if handle: handle.close()
        env.close()


def summarize(rows):
    result = {}
    for family in ('all', *FAMILIES, 'full'):
        group = [r['metrics'] for r in rows if family == 'all' or r['job']['family'] == family]
        if not group: continue
        numeric = set.intersection(*(set(k for k, v in r.items() if isinstance(v, (int, float)) and not isinstance(v, bool)) for r in group))
        result[family] = dict(n=len(group), **{k: float(np.mean([r[k] for r in group])) for k in numeric})
        needs = sum(r.get('recovery_needs', 0) for r in group)
        result[family]['recovery_success_rate'] = sum(r.get('recovery_successes', 0) for r in group) / needs if needs else 0.
    return result


def evaluate(c, checkpoints, kind, out, source_signature, workers=None):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    manifest = dict(kind=kind, jobs=jobs(c, kind), checkpoints={k: digest(v) for k, v in checkpoints.items()}, source=source_signature)
    signature = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    if (out / 'manifest.json').exists() and json.loads((out / 'manifest.json').read_text()) != manifest:
        raise ValueError('Evaluation manifest mismatch')
    write(out / 'manifest.json', manifest)
    tasks = [(job, label, checkpoint) for job in manifest['jobs'] for label, checkpoint in checkpoints.items()]
    rows = []
    def save(status):
        write(out / 'progress.json', dict(status=status, completed=len(rows), total=len(tasks), updated=time.time()))
        write(out / 'results.json', rows)
    save('running')
    try:
        with ProcessPoolExecutor(max_workers=workers or c['workers'], mp_context=mp.get_context('spawn')) as pool:
            futures = []
            for job, label, checkpoint in tasks:
                tag = hashlib.sha256(json.dumps(job, sort_keys=True).encode()).hexdigest()[:16]
                path = out / label / (tag + '.json')
                futures.append(pool.submit(run_one, c, job, label, checkpoint, str(path), signature, kind.startswith('test')))
            for future in as_completed(futures):
                rows.append(future.result()); save('running')
        summary = {label: summarize([r for r in rows if r['policy'] == label]) for label in checkpoints}
        write(out / 'summary.json', summary); save('complete')
        return summary
    except BaseException:
        save('failed'); raise


def selection(summary, baseline, c):
    """Frozen development-only selection rule; no final test metrics accepted."""
    a, b = summary['all'], baseline['all']; rule = c['selection']
    eligible = a.get('effective_invalid', 0.) <= rule['max_effective_invalid'] and a['unresolved'] <= max(.05, b['unresolved'] + rule['unresolved_allowance'])
    ca, cb = summary.get('chase', a), baseline.get('chase', b)
    ratio = (ca['damage_dealt_per_alive_min'] + 1) / (cb['damage_dealt_per_alive_min'] + 1)
    eligible = eligible and ratio >= rule['min_combat_ratio']
    da, db = summary.get('defense', a), baseline.get('defense', b)
    sa, sb = summary.get('supply', a), baseline.get('supply', b)
    w = rule['weights']
    score = w['enemy_control'] * (db['enemy_control_fraction'] - da['enemy_control_fraction'])
    score += w['recovery'] * (sa['recovery_success_rate'] - sb['recovery_success_rate'])
    score += w['combat_logratio'] * math.log(max(.01, ratio))
    score += w['deaths_per_min'] * (a['deaths'] * 60 / max(1, a['duration_s']) - b['deaths'] * 60 / max(1, b['duration_s']))
    score += w['unresolved'] * (a['unresolved'] - b['unresolved'])
    return dict(eligible=bool(eligible), score=float(score), combat_ratio=ratio)
