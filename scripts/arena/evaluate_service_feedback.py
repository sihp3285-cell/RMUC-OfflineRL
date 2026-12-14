"""Evaluate the frozen 374-feature warm start in paired station and full Arena runs."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
from statistics import fmean, median
from unittest.mock import patch

import numpy as np
import torch

from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_tasks import env as task_env
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.fullmatch_pilot7 import run as full
from rm_rl.goal_contract7.model import load as load_legacy
from rm_rl.goal_contract7.task import OBS_DIM as LEGACY_DIM
from rm_rl.radar_service_feedback import model as feedback
from rm_rl.radar_service_feedback.simulator import ProtocolAdapter
from scripts.arena import train_recovery_online as station

RUNS = ROOT / 'rm_runs'
REFERENCE = RUNS / 'radar27_recovery_fullcompare7_v1'
WARM_START = RUNS / 'radar_service_feedback_20261123_integrated/warm_start.pt'
ONLINE = RUNS / 'radar_recovery_online_20261123/last.pt'
NEW = 'feedback_374'
OLD = 'new_recovery'
STATION_LABELS = (OLD, NEW, 'online_ppo')
MATCH_LABELS = (NEW, OLD, 'resources_return', 'current', 'v3')


def read(path):
    return json.loads(path.read_text())


def station_case(config, output, group, seed, side, label):
    torch.set_num_threads(1)
    uses_feedback = label == NEW
    checkpoint = ONLINE if label == 'online_ppo' else config['candidate_recovery']
    policy = feedback.load(WARM_START) if uses_feedback else load_legacy(checkpoint)[0]
    arena = station.StationEnv(config, service_feedback=uses_feedback, module_mount_deg=0.)
    try:
        row = arena.reset(group, seed, side)
        original = hashlib.sha256(row['obs'][:LEGACY_DIM].tobytes()).hexdigest()
        hidden = torch.zeros(1, policy.hidden)
        trace = []
        with torch.inference_mode():
            while not row.get('done'):
                obs = row['obs']
                dist, _, hidden = policy(torch.from_numpy(obs)[None, None], hidden)
                goal = decode(dist.mean[0, 0].numpy(), obs)
                trace.append(dict(time_s=arena.native.frame['time'], xy=arena.position(), goal=goal.tolist()))
                row = arena.step(goal)
        result = dict(label=label, legacy_observation_sha256=original, spawn=arena.spawn,
                      heading=arena.heading, start_s=arena.start, **row['episode'])
        write(output / 'station' / f'{group}-{seed}-{side}-{label}.json', dict(result=result, trace=trace))
        return result, hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest()
    finally:
        arena.close()


def full_case(config, job, signature, label):
    if label == OLD:
        return full.one(config, job, label, signature)
    original_controller, original_attach = full.controller, full.attach
    widened = feedback.load(WARM_START)

    def controller(local, _):
        policy = original_controller(local, OLD)
        policy.models['recovery'] = widened
        return policy

    def attach(env, local, _):
        original_attach(env, local, OLD)

        def augment(_, args):
            obs, *rest = args
            features = env.sensor.navigation_features(float(env.frame['time']))
            env.execution_counts['feedback_decisions'] += 1
            env.execution_counts['feedback_heading_valid'] += int(features[2])
            env.execution_counts['feedback_velocity_valid'] += int(features[6])
            values = obs.new_tensor(features).expand(*obs.shape[:-1], -1)
            return (torch.cat((obs, values), dim=-1), *rest)

        widened.register_forward_pre_hook(augment)

    with (patch.object(task_env, 'ProtocolAdapter', partial(ProtocolAdapter, module_mount_deg=0.)),
          patch.object(full, 'controller', controller), patch.object(full, 'attach', attach)):
        return full.one(config, job, label, signature)


def verified_reference(config, historical):
    imported_sources = {OLD: Path(historical['source_probe']), 'resources_return': Path(historical['source_probe'])}
    references = read(REFERENCE / 'results.json')
    assert len(references) == len(config['conditions']) * (len(MATCH_LABELS) - 1)
    seen = set()
    for row in references:
        label, job = row['policy'], row['job']
        assert label in MATCH_LABELS[1:] and job in config['conditions']
        key = job_key(job)
        assert (key, label) not in seen
        seen.add((key, label))
        path = trace_path(imported_sources.get(label, REFERENCE), job, label)
        assert row['trace_sha256'] == digest(path)
        assert row['is_complete_game'] and row['metrics']['finished']
        row['trace_path'] = str(path)
    return references


def job_key(job):
    return f"{job['opponent']}-{job['seed']}-{job['side']}"


def trace_path(output, job, label):
    return output / 'games' / label / job_key(job) / 'trace.jsonl.gz'


def station_summary(results):
    pairs, counts = {}, {}
    for result, trace_hash in results:
        key = (result['group'], result['seed'], result['side'])
        pairs.setdefault(key, {})[result['label']] = (result, trace_hash)
    for group in ('adjacent', 'regular'):
        group_pairs = [pair for key, pair in pairs.items() if key[0] == group]
        for pair in group_pairs:
            start_keys = ('spawn', 'heading', 'start_s', 'legacy_observation_sha256')
            for (result, _) in pair.values():
                assert all(result[key] == pair[OLD][0][key] for key in start_keys)
        counts[group] = dict(conditions=len(group_pairs), identical_feedback_traces=sum(
            pair[NEW][1] == pair[OLD][1] for pair in group_pairs), policies={})
        for label in STATION_LABELS:
            rows = [pair[label][0] for pair in group_pairs]
            passed = [row for row in rows if row['passed']]
            arrivals = [row['first_arrival_s'] for row in rows if row['first_arrival_s'] is not None]
            counts[group]['policies'][label] = dict(
                entered=len(arrivals), passed=len(passed),
                median_passed_arrival_s=median(row['first_arrival_s'] for row in passed) if passed else None,
                added=sum(pair[label][0]['passed'] and not pair[OLD][0]['passed'] for pair in group_pairs),
                lost=sum(pair[OLD][0]['passed'] and not pair[label][0]['passed'] for pair in group_pairs))
    return counts


def full_summary(output, new_rows, references):
    checks = [row for row in new_rows if row['policy'] == OLD]
    candidate = [row for row in new_rows if row['policy'] == NEW]
    historical = {(job_key(row['job']), row['policy']): row for row in references}
    paired = []
    for row in new_rows:
        job, label = row['job'], row['policy']
        old = historical[(job_key(job), OLD)]
        assert row['is_complete_game'] and row['metrics']['finished']
        for name in ('engine_hash', 'rules_hash', 'all_ground_range_m', 'all_ground_aircraft_attack', 'teammate'):
            assert row['metrics'][name] == old['metrics'][name]
        path = trace_path(output, job, label)
        assert row['trace_sha256'] == digest(path)
        with gzip.open(path, 'rb') as now, gzip.open(old['trace_path'], 'rb') as before:
            equal = now.read() == before.read()
        paired.append(dict(job=job, policy=label, identical_trace_to_8192=equal,
                           damage_delta=row['metrics']['damage_dealt'] - old['metrics']['damage_dealt']))
    comparison = {}
    for label in MATCH_LABELS:
        rows = [r for r in candidate + references if r['policy'] == label]
        metrics = [r['metrics'] for r in rows]
        comparison[label] = dict(
            played=len(metrics), fresh_games=len(candidate) if label == NEW else (len(checks) if label == OLD else 0),
            wins=sum(r['win'] for r in metrics), mean_damage=fmean(r['damage_dealt'] for r in metrics),
            mean_deaths=fmean(r['deaths'] for r in metrics),
            mean_enemy_control_pct=100 * fmean(r['enemy_control_fraction'] for r in metrics),
            mean_damage_per_alive_min=fmean(r['damage_dealt_per_alive_min'] for r in metrics),
            total_recovery_decisions=sum(r['execution_counts'].get('feedback_decisions', 0) for r in rows),
            damage_delta_vs_8192=fmean(r['metrics']['damage_dealt'] - historical[(job_key(r['job']), OLD)]['metrics']['damage_dealt'] for r in rows))
    assert comparison[NEW]['total_recovery_decisions'] > 0
    return dict(policies=comparison, paired_checks=paired)


def run(output, stage, workers):
    output.mkdir(parents=True, exist_ok=False)
    historical = read(REFERENCE / 'resolved_config.json')
    config = {**historical, 'output': str(output)}
    station_config = station.configuration(16)
    layout_seeds = {'adjacent': range(23115900, 23115906), 'regular': range(23115930, 23115936)}
    checks = [config['conditions'][0], config['conditions'][3]]
    hashes = read(REFERENCE / 'manifest.json')['hashes']
    local_paths = [Path(__file__), WARM_START, REFERENCE / 'results.json', ONLINE]
    local_paths += list((ROOT / 'rm_rl/radar_service_feedback').glob('*.py'))
    local_paths += [Path(station.__file__)]
    hashes.update({str(path): digest(path) for path in local_paths})
    receipt = read(WARM_START.parent / 'RESULT.json')
    assert hashes[str(WARM_START)] == receipt['checkpoint_sha256']
    assert digest(config['candidate_recovery']) == receipt['baseline_sha256']
    assert station_config['candidate_recovery'] == config['candidate_recovery']
    signature = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    write(output / 'manifest.json', dict(signature=signature, hashes=hashes))
    full.verify(config)
    references = verified_reference(config, historical) if stage == 'full' else []
    write(output / 'plan.json', dict(stage=stage, config=config, new_weights_training_steps=0,
          module_mount_deg=0., full_conditions=config['conditions'], baseline_replays=checks,
          station_seeds={group: list(seeds) for group, seeds in layout_seeds.items()}, station_horizon_s=36,
          station_pass_dwell_s=3, original_match_arms=MATCH_LABELS[1:]))

    results = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        if stage == 'station':
            jobs = [pool.submit(station_case, station_config, output, group, seed, side, label)
                    for group, seeds in layout_seeds.items() for seed in seeds
                    for side in ('red', 'blue') for label in STATION_LABELS]
        else:
            jobs = [pool.submit(full_case, config, job, signature, NEW) for job in config['conditions']]
            jobs += [pool.submit(full_case, config, job, signature, OLD) for job in checks]
        for job in as_completed(jobs):
            results.append(job.result())
            write(output / 'progress.json', dict(completed=len(results), total=len(jobs)))
            print(f'{stage}: {len(results)}/{len(jobs)}', flush=True)
    full.verify(config)
    if stage == 'station':
        summary = station_summary(results)
    else:
        summary = full_summary(output, results, references)
        write(output / 'references.json', references)
    write(output / 'results.json', results)
    write(output / 'SUMMARY.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('station', 'full'), required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    run(args.out.resolve(), args.stage, args.workers)


if __name__ == '__main__':
    main()
