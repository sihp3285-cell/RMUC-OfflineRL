"""Benchmark frozen 8192+repair CPU inference, radio replay and unarmed navigation."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import resource
from statistics import fmean, median
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace
from unittest.mock import patch

PROCESS_START = perf_counter_ns()

import numpy as np
import torch

from rm_rl.continuous_recovery.env import contains
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.fullmatch_pilot7.run import verify
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.recovery_supervisor7 import run as fullmatch
from rm_rl.recovery_supervisor7.policy import Controller
from rm_rl.specialist7.boundary import Boundary
from rm_rl.specialist7.runtime import setup
from rm_rl.waypoint.protocol27 import ProtocolInput, value
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from rm_rl.waypoint.teachers import StrategyRunner
from scripts.arena.validate_recovery_motion import Geometry, NativeRun

REFERENCE = ROOT / 'rm_runs/sentryweave_paired_arena_20261124'
MODES = ('nominal', 'wireless_30', 'wireless_60', 'wireless_100',
         'relay_30', 'relay_100', 'position_100', 'all_100')
CLOSED_CASES = (
    ('regular', 24112411, 'red', (2.9, 9.8)),
    ('regular', 24112411, 'blue', (2.9, 9.8)),
    ('adjacent', 24112423, 'red', (5.6, 12.95)),
    ('adjacent', 24112423, 'blue', (5.6, 12.95)),
)
WINDOW = (4., 34.)
DURATION = 42


def read(path):
    return json.loads(path.read_text())


def state_rss_mib():
    return int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines()
                    if line.startswith('VmRSS:'))) / 1024.


def stats_ns(samples):
    ms = np.asarray(samples, dtype=np.float64) / 1e6
    return dict(n=len(ms), mean_ms=float(ms.mean()), p50_ms=float(np.percentile(ms, 50)),
                p95_ms=float(np.percentile(ms, 95)), p99_ms=float(np.percentile(ms, 99)),
                max_ms=float(ms.max()), above_1000ms=int(np.count_nonzero(ms > 1000.)))


def configure():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config = read(REFERENCE / 'plan.json')['config']
    verify(config)
    setup(config)
    return config


def signal_frame(frame, side, hp, ammo, contested=False, now=None):
    """Inject a calibration stimulus into the telemetry before it is encoded."""
    robots = [{**r, 'hp': hp, 'ammo': ammo} if r['team'] == side and int(r['slot']) == 7 else r
              for r in frame['robots']]
    result = {**frame, 'robots': robots}
    if now is not None:
        result.update(time=now, remaining=max(0., 420. - now))
    if contested:
        outpost = f'{side}_outpost'
        result['positions'] = {**frame['positions'], outpost: {
            **frame['positions'][outpost], 'controller': 'blue' if side == 'red' else 'red',
            'control': 'temporary'}}
    return result


class RecordDelivery(ProtocolInput):
    def __init__(self, team, identity, config):
        super().__init__(team, identity, config)
        self.packets = []

    def ingest(self, *packet):
        self.packets.append(packet)


def stimulus_delivery(config, side, duration, seed):
    radio = ProtocolAdapter(RadarConfig(**config['sensor']), side, seed)
    radio.input = RecordDelivery(side, lambda x, y: (x,y), radio.config)
    run = NativeRun(config, side, (5.1, 11.8), seed=seed, duration=60)
    try:
        frame = run.frame
        for tick in range(duration * 10):
            t = tick / 10
            phase = t % 50
            hp = 100 if 16 <= phase < 29 else 400
            ammo = 0 if 40 <= phase < 44 else 180
            radio.observe(signal_frame(frame, side, hp, ammo, 28 <= phase < 40, t))
        return list(radio.input.packets)
    finally:
        run.match.close()


class Dispatcher:
    """Same radar output logic as Env.observation -> Controller -> command.apply."""
    def __init__(self, config, side, arena):
        self.side = side
        self.guard = Geometry(arena)
        planner = Planner(self.guard, side, config['lineup']['7'])
        self.env = SimpleNamespace(planner=planner, frame={},
                                   command=Boundary(config['hysteresis'], config['boundary']))
        self.policy = Controller(config, return_enabled=True, route_enabled=False)
        self.active = False

    def decision(self, features, now):
        command = self.env.command
        located = localization(features) is not None
        active = located and value(features, 'ally.7.alive') != 0
        if not active:
            command.filter.current = command.filter.pending = None
        row = dict(obs=command.vector(features, now), decision_active=active,
                   rnn_reset=not active or not self.active)
        self.active = active
        self.env.frame['time'] = now
        raw = self.policy.predict(self.env, row)
        effective = (self.env.command.apply(features, raw, now, self.guard) if active else None)
        boundary = dict(self.env.command.last) if active else {}
        legal = effective is None or np.isfinite(effective).all() and self.guard.valid(effective)
        return active, located, raw, effective, legal, boundary


def profile(config, output, seconds):
    from rmuc_arena.engine import arena_map

    cpu = sorted(os.sched_getaffinity(0))
    import_ms = (perf_counter_ns() - PROCESS_START) / 1e6
    side = 'red'
    pre_load_rss = state_rss_mib()
    start = perf_counter_ns()
    dispatch = Dispatcher(config, side, arena_map('rmuc2027'))
    init_ms = (perf_counter_ns() - start) / 1e6
    post_load_rss = state_rss_mib()
    model_sizes = {}
    for label, key in (('chase','chase'), ('recovery','candidate_recovery')):
        model = dispatch.policy.models[label]
        path = Path(config[key])
        model_sizes[label] = dict(parameters=sum(p.numel() for p in model.parameters()),
                                  critic_parameters=sum(p.numel() for p in model.critic.parameters()),
                                  state_tensor_bytes=sum(t.numel()*t.element_size() for t in model.state_dict().values()),
                                  file_bytes=path.stat().st_size, sha256=digest(path))
    packets = stimulus_delivery(config, side, seconds + 1, 24112486)
    receiver = ProtocolInput(side, lambda x, y: (x,y), RadarConfig(**config['sensor']))
    calls, model_samples = [], defaultdict(list)
    started = {}
    hooks = []
    for name, model in dispatch.policy.models.items():
        def enter(module, args, name=name):
            started[name] = perf_counter_ns()
        def leave(module, args, result, name=name):
            model_samples[name].append(perf_counter_ns() - started.pop(name))
        hooks.extend((model.register_forward_pre_hook(enter), model.register_forward_hook(leave)))
    index = 0
    for step in range(seconds):
        # The exact phase offset used after two 130 ms simulated relay hops.
        now = step + .3
        start_wall, start_cpu = perf_counter_ns(), process_time_ns()
        while index < len(packets) and packets[index][3] <= now + 1e-8:
            receiver.ingest(*packets[index])
            index += 1
        features = receiver.vector(now)
        arrival_done = perf_counter_ns()
        active, located, raw, effective, legal, boundary = dispatch.decision(features, now)
        finish_cpu, finish_wall = process_time_ns(), perf_counter_ns()
        calls.append(dict(time_s=now, branch=dispatch.policy.action_source, active=active,
                          output=effective is not None, legal=bool(legal),
                          raw_invalid=bool(boundary.get('raw_invalid')),
                          route_unavailable=bool(boundary.get('route_unavailable')),
                          decode_ns=arrival_done-start_wall, dispatch_ns=finish_wall-arrival_done,
                          total_ns=finish_wall-start_wall, cpu_ns=finish_cpu-start_cpu))
    for hook in hooks:
        hook.remove()
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.
    runtime_rss = state_rss_mib()
    # A longer actor-only microbenchmark on the actual shape, with a warmed map
    # encoder and a genuine packet observation. No scheduler or route queries.
    obs = dispatch.env.command.vector(features, now)
    for name, model in dispatch.policy.models.items():
        width = 366 if name=='recovery' else 334
        actual = np.concatenate((obs, np.zeros(width-len(obs), dtype=np.float32)))
        if name == 'recovery':
            # Construct the extra features through the actual recovery task.
            from rm_rl.recovery_supervisor7.tasks import SupplyTask
            task = SupplyTask(dispatch.env.planner, now, dispatch.policy.demand)
            task.update(obs, now)
            actual[334:] = task.vector()
        inputs = torch.from_numpy(actual)[None,None]
        hidden = torch.zeros(1, model.hidden)
        sample_ns = []
        with torch.no_grad():
            for k in range(1100):
                start = perf_counter_ns()
                _, _, hidden = model(inputs, hidden)
                elapsed = perf_counter_ns()-start
                if k >= 100:
                    sample_ns.append(elapsed)
        model_sizes[name]['actor_warm'] = stats_ns(sample_ns)
        model_sizes[name]['actor_on_replay'] = stats_ns(model_samples[name]) if model_samples[name] else None
    grouped = defaultdict(list)
    for r in calls:
        grouped[r['branch']].append(r['total_ns'])
    assert {'chase_network','recovery_network','ammo_supply_rule','return_goal_rule'}.issubset(grouped)
    assert all(r['legal'] for r in calls)
    result = dict(cpu_affinity=cpu, torch_threads=torch.get_num_threads(), torch=torch.__version__,
                  python=platform.python_version(), numpy=np.__version__, imports_setup_ms=import_ms,
                  controller_map_init_ms=init_ms, rss_before_load_mib=pre_load_rss,
                  rss_after_load_mib=post_load_rss, rss_steady_mib=runtime_rss, replay_peak_mib=peak_rss,
                  phase='received_payload_to_effective_coordinate', seconds_of_synthetic_match_time=seconds,
                  protocol_decode=stats_ns([r['decode_ns'] for r in calls]),
                  controller_boundary=stats_ns([r['dispatch_ns'] for r in calls]),
                  radar_pipeline=stats_ns([r['total_ns'] for r in calls]),
                  branch={k:stats_ns(v) for k,v in grouped.items()}, models=model_sizes,
                  cpu_one_core_pct_at_1hz=fmean(r['cpu_ns'] for r in calls)/1e7,
                  coordinates=sum(r['output'] for r in calls), invalid=sum(not r['legal'] for r in calls),
                  raw_invalid=sum(r['raw_invalid'] for r in calls),
                  route_unavailable=sum(r['route_unavailable'] for r in calls))
    write(output, result)
    write(output.with_name(output.stem + '_samples.json'), calls)


def burst_interval(mode, now, window):
    if mode == 'nominal' or not window[0] <= now < window[1]:
        return False
    percentage = int(mode.split('_')[1])
    return (now-window[0]) % 10 < 10 * percentage / 100


class DropInput(ProtocolInput):
    def __init__(self, side, identity, sensor_config, mode, window=WINDOW):
        super().__init__(side, identity, sensor_config)
        self.mode, self.extra_drops = mode, Counter()
        self.window = window

    def ingest(self, command, payload, source_time, arrival, route):
        route_mode = self.mode.split('_')[0]
        selected = route_mode in (route, 'all') or (route_mode == 'position' and command == 0x0203)
        if selected and burst_interval(self.mode, source_time, self.window):
            self.extra_drops[route_mode if route_mode == 'position' else route] += 1
            return
        super().ingest(command, payload, source_time, arrival, route)


def unarmed_case(config, mode, case, directory, *, request_start):
    torch.set_num_threads(1)
    setup(config)
    from rmuc_arena.engine import arena_map

    layout, seed, side, xyz = case
    run = NativeRun(config, side, xyz, seed=seed, duration=DURATION + 3)
    adapter = ProtocolAdapter(RadarConfig(**config['sensor']), side, seed+193)
    adapter.input = DropInput(side, lambda x,y:(x,y), adapter.config, mode)
    dispatch = Dispatcher(config, side, arena_map('rmuc2027'))
    station = next(z for z in dispatch.guard.arena['zones'] if z['id'] == 'red_supply')
    drive = StrategyRunner(config['baseline'], str(Path(config['app'])/'rmuc_arena')).module.drive
    current, memory = None, {}
    samples, old_position = [], None
    first_arrival, best_streak, streak, distance = None, 0, 0, 0.
    try:
        for tick in range(DURATION*20):
            frame = run.frame
            now = frame['time']
            recorded = signal_frame(frame, side, hp=100, ammo=180)
            received = adapter.observe(recorded)
            position = canonical_xy(*run.position, side)
            if old_position is not None:
                distance += math.dist(old_position, position)
            old_position = position
            if now >= max(.3, request_start) and tick % 20 == 6:
                active, located, raw, current, legal, boundary = dispatch.decision(received, now)
                samples.append(dict(time_s=now, self_xy_valid=located, active=active,
                                    liveness_known=value(received,'ally.7.alive') is not None,
                                    branch=dispatch.policy.action_source,
                                    enemy_pose_valid=sum(value(received,f'enemy.{i}.x') is not None
                                                         for i in (1,3,4,7)),
                                    goal=None if current is None else list(map(float,current)),
                                    xy=list(position), legal=bool(legal),
                                    route_unavailable=bool(boundary.get('route_unavailable')),
                                    raw_invalid=bool(boundary.get('raw_invalid'))))
            # The original execution gate also checks current localization between decisions.
            effective_now = current if localization(received) is not None else None
            physical = None if effective_now is None else canonical_xy(*map(float,effective_now),side)
            command = drive(run.robot, physical, frame, memory, .08)
            frame = run.step(command)
            in_station = (run.robot['zone_contacts'].get(side+'_supply',0) > 0
                          and contains(canonical_xy(*run.position,side),station))
            streak = streak + 1 if in_station else 0
            best_streak = max(best_streak,streak)
            if in_station and first_arrival is None:
                first_arrival = frame['time']
    finally:
        run.match.close()
    gaps = [r for r in samples if WINDOW[0] + .65 <= r['time_s'] < WINDOW[1]]
    after_gap = [r for r in samples if r['time_s'] >= WINDOW[1]]
    result = dict(mode=mode, case=case, request_start_s=request_start,
                  decisions=len(samples), first_arrival_s=first_arrival,
                  passed_station=best_streak >= 60, dwell_s=best_streak*.05, trajectory_distance_m=distance,
                  extra_drops=dict(adapter.input.extra_drops),
                  valid_self_decisions=sum(r['self_xy_valid'] for r in gaps),
                  enemy_pose_observations=sum(r['enemy_pose_valid'] for r in gaps),
                  in_window_decisions=len(gaps), coordinates=sum(r['goal'] is not None for r in gaps),
                  no_location_decisions=sum(not r['self_xy_valid'] for r in samples),
                  coordinates_with_unknown_liveness=sum(not r['liveness_known'] and r['goal'] is not None
                                                        for r in samples),
                  coordinates_without_location=sum(not r['self_xy_valid'] and r['goal'] is not None for r in samples),
                  illegal=sum(not r['legal'] for r in samples),
                  route_unavailable=sum(r['route_unavailable'] for r in samples),
                  post_window_first_valid_delay_s=next((r['time_s']-WINDOW[1] for r in after_gap
                                                         if r['self_xy_valid']), None),
                  post_window_first_goal_delay_s=next((r['time_s']-WINDOW[1] for r in after_gap
                                                        if r['goal'] is not None), None))
    assert result['illegal']==result['coordinates_without_location']==0
    write(directory / f'{mode}-{layout}-{seed}-{side}.json', dict(result=result, samples=samples))
    return result


def stress(config, out, workers, request_start):
    out.mkdir(exist_ok=False)
    output = out / 'cases'
    rows = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        execute = partial(unarmed_case, request_start=request_start)
        for row in pool.map(execute, [config]*(len(MODES)*len(CLOSED_CASES)),
                            [mode for mode in MODES for _ in CLOSED_CASES],
                            list(CLOSED_CASES)*len(MODES), [output]*(len(MODES)*len(CLOSED_CASES))):
            rows.append(row)
            if len(rows)%len(CLOSED_CASES)==0:
                print(f"{row['mode']}: {len(rows)}/{len(MODES)*len(CLOSED_CASES)}", flush=True)
    grouped={}
    for mode in MODES:
        filtered=[r for r in rows if r['mode']==mode]
        summary = {key:sum(r[key] for r in filtered) for key in
                   ('passed_station','in_window_decisions','coordinates','valid_self_decisions',
                    'enemy_pose_observations','no_location_decisions','coordinates_without_location',
                    'coordinates_with_unknown_liveness',
                    'illegal','route_unavailable')}
        arrivals=[r['first_arrival_s'] for r in filtered if r['first_arrival_s'] is not None]
        recovery=[r['post_window_first_goal_delay_s'] for r in filtered
                  if r['post_window_first_goal_delay_s'] is not None]
        grouped[mode]=dict(cases=len(filtered), arrived=len(arrivals), **summary,
                           median_arrival_s=median(arrivals) if arrivals else None,
                           max_first_goal_delay_s=max(recovery) if recovery else None,
                           missing_goal_after_window=len(filtered)-len(recovery))
    write(out/'stress.json',dict(protocol=config['sensor'], window_s=WINDOW, modes=grouped,
                                criteria=dict(continuous_dwell_s=3, unarmed=True, request_start_s=request_start,
                                              simulated_hp=100, simulated_allowance=180),
                                cases=rows))
    references = [r for r in read(REFERENCE/'results.json') if r['policy']=='resources_return']
    for r in references:
        job = r['job']
        trace = REFERENCE/'games/resources_return'/'{opponent}-{seed}-{side}'.format(**job)/'trace.jsonl.gz'
        assert r['metrics']['finished'] and digest(trace)==r['trace_sha256']
    write(out/'full_reference.json',dict(reused_complete_matches=len(references), entries=references,
                                        manifest_sha256=digest(REFERENCE/'manifest.json')))


def full_case(config, job, mode, signature):
    radios = []

    def make_radio(sensor, side, seed):
        radio = ProtocolAdapter(sensor, side, seed)
        radio.input = DropInput(side, lambda x,y:(x,y), sensor, mode, (4.,420.))
        radios.append(radio)
        return radio

    def stock_attach(env, local):
        env.planner = Planner(env.guard, env.side, local['lineup']['7'])
        env.execution_counts = Counter()

    with patch.object(arena_env, 'ProtocolAdapter', make_radio), patch.object(fullmatch,'attach',stock_attach):
        row = fullmatch.one(config, job, 'resources_return', signature)
    assert len(radios)==1 and row['metrics']['finished']
    return dict(row, wireless_mode=mode, added_drops=dict(radios[0].input.extra_drops))


def full_radio(config, out, workers):
    import hashlib

    out.mkdir(exist_ok=False)
    modes = ('wireless_30','wireless_60','wireless_100')
    jobs = [j for j in config['conditions'] if j['opponent']=='opus_guard']
    prior = [r for r in read(REFERENCE/'results.json') if r['policy']=='resources_return' and r['job'] in jobs]
    assert len(prior)==len(jobs)==2
    for r in prior:
        path = REFERENCE/'games/resources_return'/'{opponent}-{seed}-{side}'.format(**r['job'])/'trace.jsonl.gz'
        assert r['metrics']['finished'] and digest(path)==r['trace_sha256']
    source = read(REFERENCE/'manifest.json')['hashes']
    source[str(Path(__file__).resolve())] = digest(__file__)
    specs = {}
    for mode in modes:
        local = dict(config, output=str((out/mode).resolve()))
        signature = hashlib.sha256(json.dumps(dict(config=local, mode=mode, hashes=source), sort_keys=True).encode()).hexdigest()
        write(out/mode/'manifest.json',dict(signature=signature, hashes=source))
        specs[mode]=(local,signature)
    write(out/'plan.json',dict(window_s=[4.,420.], opponent_jobs=jobs, added_modes=modes,
                               source_reference=str(REFERENCE), strategy='8192+repair stock drive'))
    rows=[]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        future=[pool.submit(full_case, specs[mode][0], job, mode, specs[mode][1])
                for mode in modes for job in jobs]
        for f in as_completed(future):
            row=f.result()
            mode=row['wireless_mode']
            ref=next(r for r in prior if r['job']==row['job'])
            for key in ('engine_hash','rules_hash','teammate','opponent','initial_hp'):
                assert row['metrics'][key]==ref['metrics'][key]
            trace=out/mode/'games/resources_return'/'{opponent}-{seed}-{side}'.format(**row['job'])/'trace.jsonl.gz'
            assert digest(trace)==row['trace_sha256']
            assert row['added_drops']['wireless']>0
            rows.append(row)
            write(out/'partial.json',rows)
            print(f"full radio {len(rows)}/{len(future)}: {mode} {row['job']['side']}",flush=True)
    all_rows=[dict(r,wireless_mode='nominal',added_drops={}) for r in prior]+rows
    summary={}
    for mode in ('nominal',*modes):
        entries=[r for r in all_rows if r['wireless_mode']==mode]
        metrics=[r['metrics'] for r in entries]
        summary[mode]=dict(games=len(entries), wins=int(sum(m['win'] for m in metrics)),
                           mean_damage=fmean(m['damage_dealt'] for m in metrics),
                           deaths=sum(m['deaths'] for m in metrics),
                           mean_enemy_control_pct=100*fmean(m['enemy_control_fraction'] for m in metrics),
                           mean_stuck_s=fmean(m['stuck_cmd_s'] for m in metrics),
                           recovery_successes=sum(m['recovery_successes'] for m in metrics),
                           recovery_needs=sum(m['recovery_needs'] for m in metrics))
    write(out/'full_radio.json',dict(new_games=len(rows),reused_games=len(prior),summary=summary,rows=all_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--stage',choices=('profile','stress','full-radio'),required=True)
    parser.add_argument('--seconds',type=int,default=250)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--request-start',type=float,default=0.3,
                        help='virtual match time of first service request in unarmed stress trials')
    args=parser.parse_args()
    config=configure()
    if args.stage=='profile':
        profile(config,args.out,args.seconds)
    elif args.stage=='stress':
        if not 0. <= args.request_start < DURATION:
            parser.error('--request-start must fit in the unarmed trial window')
        stress(config,args.out,args.workers,args.request_start)
    else:
        full_radio(config,args.out,args.workers)


if __name__=='__main__':
    main()
