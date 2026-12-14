"""Compare GRU capacity on paired, unarmed service navigation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from rm_rl.continuous_recovery.env import contains, distance
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.model import decode_tensor
from rm_rl.goal_contract7.boundary import Boundary
from rm_rl.goal_contract7.model import Policy, load, save
from rm_rl.recovery_motion_stop import RecoveryMotion
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from scripts.arena.compare_recovery_stop_full import Conditional, request_recovery
from scripts.arena.validate_recovery_motion import CONFIG, Geometry, NativeRun, Planner, build_drive, setup

CENTER = (5.427080479912321, 13.919901084737123)
HEADING = 2.3858185753530474
SEED = 231123
UPDATES = 240
HORIZON = 36
DURATION = 60
VARIANTS = ('baseline', 'tuned128', 'tuned256')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


@torch.no_grad()
def widen(source, width):
    old = source.hidden
    if width <= old:
        raise ValueError('New hidden dimension must be larger')
    model = Policy(source.map_grid[0].cpu().numpy(), source.polygons, width)
    original = source.state_dict()
    state = model.state_dict()
    for name, value in original.items():
        if state[name].shape == value.shape and not name.startswith('rnn.'):
            state[name].copy_(value)
    for name in ('weight_ih_l0', 'weight_hh_l0', 'bias_ih_l0', 'bias_hh_l0'):
        previous = original['rnn.' + name]
        target = state['rnn.' + name]
        for gate in range(3):
            rows = slice(gate * width, gate * width + old)
            target[rows].zero_()
            if name == 'weight_hh_l0':
                target[rows, :old].copy_(previous[gate * old:(gate + 1) * old])
            else:
                target[rows].copy_(previous[gate * old:(gate + 1) * old])
    state['actor.weight'].zero_()
    state['actor.weight'][:, :old].copy_(original['actor.weight'])
    state['critic.0.weight'].zero_()
    state['critic.0.weight'][:, :old].copy_(original['critic.0.weight'][:, :old])
    state['critic.0.weight'][:, width:].copy_(original['critic.0.weight'][:, old:])
    model.load_state_dict(state)
    return model


def episode(args):
    config, out, split, group, seed, side, variant = args
    torch.set_num_threads(1)
    setup(config)
    from rmuc_arena.engine import arena_map

    guard = Geometry(arena_map('rmuc2027'))
    planner = Planner(guard, side, config['lineup']['7'])
    zone = next(z for z in guard.arena['zones'] if z['id'] == 'red_supply')
    rng = Random(seed)
    for _ in range(1000):
        if group == 'adjacent':
            radius = rng.uniform(.25, .85)
            angle = rng.uniform(-math.pi, math.pi)
            spawn = [CENTER[0] + radius * math.cos(angle), CENTER[1] + radius * math.sin(angle)]
        else:
            spawn = [rng.uniform(.8, 7.), rng.uniform(8.5, 14.)]
            if math.dist(spawn, CENTER) < 1.:
                continue
        if .7 <= distance(spawn, zone) < 4. and planner.safe.valid(spawn):
            break
    else:
        raise RuntimeError(f'No legal spawn for {seed}')
    heading = HEADING if group == 'adjacent' else rng.uniform(-math.pi, math.pi)
    if side == 'blue':
        heading -= math.pi
    native = NativeRun(config, side, spawn, heading, seed, duration=DURATION)
    try:
        policy = Conditional(config, handoff=False)
        if variant.startswith('tuned'):
            model = load(out / f'{variant}.pt')[0]
            policy.models['recovery'] = model
            policy.h['recovery'] = torch.zeros(1, model.hidden)

        actor_input = None

        def capture(_model, values):
            nonlocal actor_input
            actor_input = values[0][0, 0].numpy().copy()

        policy.models['recovery'].register_forward_pre_hook(capture)
        boundary = Boundary(config, None)
        env = SimpleNamespace(command=boundary, planner=planner, frame=native.frame)
        move = RecoveryMotion(boundary, guard, side,
                              lambda: build_drive(config, side, planner, boundary).executor.module.drive)
        radar = ProtocolAdapter(RadarConfig(**config['sensor']), side, seed + 193)
        features = radar.observe(native.frame)
        while localization(features) is None and native.frame['time'] < 3.:
            features = radar.observe(native.step({'move': (0., 0.)}))
        if localization(features) is None:
            raise RuntimeError(f'Startup localization unavailable for {seed}, {side}')
        start = native.frame['time']
        spawn_actual = list(canonical_xy(*native.position, side))
        first = None
        streak = best = 0
        trace, observations, targets, resets = [], [], [], []
        after_gap = True
        first_obs_hash = None
        for i in range(HORIZON):
            env.frame = native.frame
            now = env.frame['time']
            active = localization(features) is not None
            row = dict(obs=boundary.vector(features, now), rnn_reset=i == 0 or after_gap,
                       decision_active=active)
            row = request_recovery(row, now, 0., DURATION)
            actor_input = None
            goal = policy.predict(env, row)
            if policy.action_source == 'recovery_network':
                if variant == 'direct':
                    goal = np.asarray(policy.task.goal, np.float32).copy()
                if first_obs_hash is None:
                    first_obs_hash = hashlib.sha256(actor_input.tobytes()).hexdigest()
                if best < 60:
                    observations.append(actor_input)
                    targets.append(goal)
                    resets.append(after_gap)
                after_gap = False
            else:
                after_gap = True
            used = move.prepare(row['obs'], goal, now)
            trace.append(dict(t=round(now - start, 2), source=policy.action_source,
                              proposal=goal.tolist(), effective=None if used is None else used.tolist(),
                              xy=canonical_xy(*native.position, side)))
            for _ in range(20):
                frame = native.step(move.command(native.robot, native.frame))
                move.acknowledge_step(frame)
                features = radar.observe(frame)
                contact = native.robot['zone_contacts'].get(side + '_supply', 0) > 0
                inside = contact and contains(canonical_xy(*native.position, side), zone)
                streak = streak + 1 if inside else 0
                best = max(best, streak)
                if inside and first is None:
                    first = round(frame['time'] - start, 2)

        stem = out / split / f'{group}-{seed}-{side}-{variant}'
        result = dict(group=group, seed=seed, side=side, variant=variant, spawn=spawn_actual,
                      heading=heading, first_observation_sha256=first_obs_hash, start_s=start,
                      first_arrival_s=first, dwell_s=round(best * .05, 2), passed=best >= 60)
        if split == 'train' and result['passed']:
            np.savez_compressed(stem.with_suffix('.npz'), obs=np.asarray(observations, np.float32),
                                goal=np.asarray(targets, np.float32), starts=np.asarray(resets, np.float32))
        write_json(stem.with_suffix('.json'), dict(result=result, trace=trace))
        return result
    finally:
        native.match.close()


def sample_batch(data, indices, device):
    items = [data[i] for i in indices]
    length = max(len(d['obs']) for d in items)
    obs = np.zeros((length, len(items), 366), np.float32)
    goal = np.zeros((length, len(items), 2), np.float32)
    starts, weights = (np.zeros((length, len(items)), np.float32) for _ in range(2))
    for j, item in enumerate(items):
        n = len(item['obs'])
        obs[:n, j], goal[:n, j], starts[:n, j] = item['obs'], item['goal'], item['starts']
        weights[:n, j] = 1. / n
    return tuple(torch.from_numpy(x).to(device) for x in (obs, goal, starts, weights))


def train(out, config):
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    device = torch.device('cuda')
    base = load(config['candidate_recovery'])[0]
    expanded = widen(base, 256)
    files = {group: sorted((out / 'train').glob(f'{group}-*.npz'))
             for group in ('adjacent', 'regular')}
    dataset = {}
    for group, group_files in files.items():
        if len({path.stem.split('-')[1] for path in group_files}) < 8:
            raise RuntimeError(f'Insufficient successful {group} teacher layouts')
        dataset[group] = []
        for path in group_files:
            with np.load(path) as episode_data:
                item = dict(episode_data.items())
                assert item['obs'].shape == (len(item['goal']), 366)
                assert len(item['obs']) and item['starts'][0] == 1.
                dataset[group].append(item)

    obs, _, starts, weights = sample_batch(dataset['adjacent'], range(8), 'cpu')
    with torch.no_grad():
        mean128 = base(obs, torch.zeros(8, 128), starts=starts)[0].mean
        mean256 = expanded(obs, torch.zeros(8, 256), starts=starts)[0].mean
        gap = (decode_tensor(mean128, obs) - decode_tensor(mean256, obs)).norm(dim=-1)
        error = float(gap[weights > 0].max())
    assert error < 1e-4, error

    variants = {'tuned128': deepcopy(base), 'tuned256': expanded}
    metrics = dict(device=torch.cuda.get_device_name(), warm_start_max_m=error,
                   training_examples={g: len(data) for g, data in dataset.items()},
                   training_steps={g: sum(len(e['obs']) for e in data) for g, data in dataset.items()})
    for label, model in variants.items():
        model.to(device).train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0002)
        rng = np.random.default_rng(SEED)
        losses = []
        for step in range(UPDATES):
            obs_a, goal_a, starts_a, w_a = sample_batch(
                dataset['adjacent'], rng.integers(len(dataset['adjacent']), size=8), device)
            obs_r, goal_r, starts_r, w_r = sample_batch(
                dataset['regular'], rng.integers(len(dataset['regular']), size=8), device)
            total = 0.
            for obs, goal, starts, mask in ((obs_a, goal_a, starts_a, w_a),
                                            (obs_r, goal_r, starts_r, w_r)):
                hidden = torch.zeros(obs.shape[1], model.hidden, device=device)
                dist, _, _ = model(obs, hidden, starts=starts)
                pred = decode_tensor(dist.mean, obs)
                loss = F.smooth_l1_loss(pred, goal, reduction='none').sum(-1)
                total = total + (loss * mask).sum() / mask.sum()
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(total.detach()))
            if (step + 1) % 60 == 0:
                print(label, step + 1, 'loss', round(float(np.mean(losses[-60:])), 5), flush=True)
        convention = dict(config, hidden=model.hidden)
        save(out / f'{label}.pt', model.cpu().eval(), convention, digest(out / 'protocol.json'),
             stage='unarmed_service_imitation', updates=UPDATES)
        metrics[label] = dict(parameters=sum(p.numel() for p in model.parameters()),
                              loss_first_60=float(np.mean(losses[:60])),
                              loss_last_60=float(np.mean(losses[-60:])),
                              sha256=digest(out / f'{label}.pt'))
    write_json(out / 'training.json', metrics)


def protocol(config):
    source = config['candidate_recovery']
    return dict(training=dict(adjacent=list(range(23112301, 23112325)),
                              regular=list(range(23112331, 23112355))),
                evaluation=dict(adjacent=list(range(23112401, 23112413)),
                                regular=list(range(23112431, 23112443))),
                variants=list(VARIANTS), sides=['red', 'blue'], horizon_s=HORIZON,
                dwell_s=3, heading_adjacent=HEADING, no_shooting=True,
                other_robot_commands=False, gpu_updates=UPDATES, random_seed=SEED,
                baseline_sha256=digest(source), settings_sha256=digest(CONFIG),
                entry_sha256=digest(__file__))


def measure(args, phase, settings, config):
    split = 'train' if phase == 'training' else 'eval'
    groups = [(group, seed, side, variant)
              for group, seeds in settings[phase].items() for seed in seeds for side in settings['sides']
              for variant in (('direct' if group == 'adjacent' else 'baseline',)
                              if split == 'train' else settings['variants'])]
    out = args.out
    (out / split).mkdir(exist_ok=True)
    jobs = [(config, out, split, *key) for key in groups]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = []
        for row in pool.map(episode, jobs):
            results.append(row)
            if len(results) % 12 == 0:
                print(split, len(results), '/', len(jobs), flush=True)
    if split == 'eval':
        for i in range(0, len(results), 3):
            a, b, c = results[i:i + 3]
            for field in ('spawn', 'heading', 'start_s', 'first_observation_sha256'):
                assert a[field] == b[field] == c[field], (a, b, c)
    write_json(out / f'{split}_results.json', results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=['collect', 'train', 'evaluate'], required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    settings = protocol(config)
    if args.stage == 'collect':
        args.out.mkdir(parents=True, exist_ok=False)
        write_json(args.out / 'protocol.json', settings)
        measure(args, 'training', settings, config)
    else:
        if json.loads((args.out / 'protocol.json').read_text()) != settings:
            raise ValueError('Frozen protocol, code or baseline changed')
        if args.stage == 'train':
            train(args.out, config)
        else:
            measure(args, 'evaluation', settings, config)


if __name__ == '__main__':
    main()
