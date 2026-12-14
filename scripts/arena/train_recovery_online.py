"""Continue PPO in unarmed Arena and compare weights on matched service visits."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import random
import traceback

import numpy as np
import torch

from rm_rl.adaptive_cross7.support_v2 import ConditionalDemand
from rm_rl.continuous.env import privileged
from rm_rl.continuous_recovery.env import contains, distance
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.model import decode
from rm_rl.goal_contract7.boundary import Boundary
from rm_rl.goal_contract7.model import load, save
from rm_rl.goal_contract7.parallel import Parallel
from rm_rl.goal_contract7.training import collect_rollout, optimize, require_gpu
from rm_rl.radar_service_feedback.simulator import ProtocolAdapter as FeedbackAdapter, augment_observation
from rm_rl.recovery_motion_stop import RecoveryMotion
from rm_rl.recovery_supervisor7.tasks import SupplyTask
from rm_rl.specialist7.boundary import DestinationGuard
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from scripts.arena.compare_recovery_stop_full import request_recovery
from scripts.arena.train_recovery_width import CENTER, DURATION, HEADING, HORIZON, digest, write_json
from scripts.arena.validate_recovery_motion import CONFIG, Geometry, NativeRun, Planner, build_drive, setup

INITIAL_RUN = CONFIG.parents[2] / 'rm_runs/radar27_goal_contract7_near_ppo_resume3'
DEMOS = (CONFIG.parents[2] / 'rm_runs/radar27_goal_contract7_aggressive_v2'
         / 'recovery/stages/near/demonstrations/episodes')
TRAIN_BASE = 23300000
EVAL_BASE = (23112800, 23112830)
RANDOM_SEED = 231123
SAMPLE_TARGET = 8192
BUDGET = 12288
BATCH = 512
CRITIC_WARMUP = 1024


class StationEnv:
    """Native simulator with a fixed low-resource request and no other robot policies."""
    def __init__(self, config, *, service_feedback=False, module_mount_deg=None):
        setup(config)
        from rmuc_arena.engine import arena_map

        self.cfg = config
        self.service_feedback = service_feedback
        self.module_mount_deg = module_mount_deg
        self.guard = Geometry(arena_map('rmuc2027'))
        self.station = next(z for z in self.guard.arena['zones'] if z['id'] == 'red_supply')
        self.native = None

    def make_radar(self, config, side, seed):
        if self.service_feedback:
            return FeedbackAdapter(config, side, seed, module_mount_deg=self.module_mount_deg)
        return ProtocolAdapter(config, side, seed)

    def reset(self, group, seed, side, *, heading_offset_deg=0.):
        self.close()
        self.side = side
        self.seed = seed
        self.group = group
        self.planner = Planner(self.guard, side, self.cfg['lineup']['7'])
        rng = random.Random(seed)
        for _ in range(1000):
            if group == 'adjacent':
                radius, theta = rng.uniform(.25, .85), rng.uniform(-math.pi, math.pi)
                spawn = [CENTER[0] + radius * math.cos(theta), CENTER[1] + radius * math.sin(theta)]
            else:
                spawn = [rng.uniform(.8, 7.), rng.uniform(8.5, 14.)]
                if math.dist(spawn, CENTER) < 1.:
                    continue
            if .7 <= distance(spawn, self.station) < 4. and self.planner.safe.valid(spawn):
                break
        else:
            raise RuntimeError(f'No valid starting point for {seed}')
        self.heading = (HEADING if group == 'adjacent' else rng.uniform(-math.pi, math.pi))
        self.heading += math.radians(heading_offset_deg)
        if side == 'blue':
            self.heading -= math.pi

        self.native = NativeRun(self.cfg, side, spawn, self.heading, seed, duration=DURATION)
        self.radar = self.make_radar(RadarConfig(**self.cfg['sensor']), side, seed + 193)
        self.features = self.radar.observe(self.native.frame)
        while localization(self.features) is None and self.native.frame['time'] < 3.:
            self.features = self.radar.observe(self.native.step({'move': (0., 0.)}))
        if localization(self.features) is None:
            raise RuntimeError(f'No received startup localization for {seed} {side}')
        self.start = self.native.frame['time']
        self.spawn = self.position()
        self.first_arrival = None
        self.streak = self.best = self.steps = self.actor_steps = 0
        self.demand = ConditionalDemand(self.cfg)
        self.task = SupplyTask(self.planner, self.start, self.demand)
        self.boundary = Boundary(self.cfg, self.task)
        self.motion = RecoveryMotion(self.boundary, self.guard, side,
                                     lambda: build_drive(self.cfg, side, self.planner, self.boundary).executor.module.drive)
        return self.observation()

    def position(self):
        return canonical_xy(*self.native.position, self.side)

    def observation(self):
        now = self.native.frame['time']
        row = request_recovery({'obs': self.boundary.vector(self.features, now)}, now, 0., DURATION)
        self.policy_obs = row['obs']
        self.demand.update(self.policy_obs, now)
        self.task.update(self.policy_obs, now)
        obs = np.concatenate((self.policy_obs, self.task.vector())).astype(np.float32)
        if self.service_feedback:
            obs = augment_observation(obs, self.radar, now)
        return dict(obs=obs,
                    privileged=privileged(self.native.frame, self.side), rnn_reset=self.steps == 0)

    def step(self, goal):
        now = self.native.frame['time']
        before = distance(self.position(), self.station)
        previously_arrived = self.first_arrival is not None
        effective = self.motion.prepare(self.policy_obs, goal, now)
        active = self.motion.stop_reason is None and not self.boundary.last.get('task_override', False)
        for _ in range(20):
            frame = self.native.step(self.motion.command(self.native.robot, self.native.frame))
            self.motion.acknowledge_step(frame)
            self.features = self.radar.observe(frame)
            inside = (self.native.robot['zone_contacts'].get(self.side + '_supply', 0) > 0
                      and contains(self.position(), self.station))
            self.streak = self.streak + 1 if inside else 0
            self.best = max(self.best, self.streak)
            if inside and self.first_arrival is None:
                self.first_arrival = round(frame['time'] - self.start, 2)
        self.steps += 1
        self.actor_steps += int(active)
        passed = self.best >= 60
        done = passed or self.steps >= HORIZON or self.motion.stop_reason is not None
        progress = .35 * float(np.clip(before - distance(self.position(), self.station), -2., 2.))
        reward = progress - .025 + float(not previously_arrived and self.first_arrival is not None) + 4. * passed
        if active and effective is None:
            reward -= .05
        row = self.observation()
        row.update(reward=reward, done=done, truncated=False, action_active=active)
        if done:
            row['episode'] = dict(seed=self.seed, side=self.side, group=self.group, steps=self.steps,
                                  actor_steps=self.actor_steps, passed=passed,
                                  first_arrival_s=self.first_arrival, dwell_s=round(self.best * .05, 2),
                                  stop_reason=self.motion.stop_reason)
        return row

    def close(self):
        if self.native is not None:
            self.native.match.close()
            self.native = None


def train_worker(connection, config, worker_id):
    env = None
    try:
        torch.set_num_threads(1)
        env = StationEnv(config)
        index = 0
        group = 'adjacent' if worker_id % 2 == 0 else 'regular'

        def reset():
            nonlocal index
            seed = TRAIN_BASE + index * config['workers'] + worker_id
            side = 'red' if (worker_id // 2 + index) % 2 == 0 else 'blue'
            index += 1
            return env.reset(group, seed, side)

        connection.send(dict(ok=True, value=reset()))
        while True:
            operation, goal = connection.recv()
            if operation == 'close':
                break
            value = env.step(goal)
            if value['done']:
                value.update(reset())
            connection.send(dict(ok=True, value=value))
    except EOFError:
        pass
    except Exception:
        connection.send(dict(ok=False, error=traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        connection.close()


class StationPool(Parallel):
    def __init__(self, config):
        context = mp.get_context('spawn')
        self.pipes, self.processes = [], []
        try:
            for index in range(config['workers']):
                receiver, sender = context.Pipe()
                process = context.Process(target=train_worker, args=(sender, config, index), daemon=True)
                process.start()
                sender.close()
                self.pipes.append(receiver)
                self.processes.append(process)
            self.initial = self.receive()
        except BaseException:
            self.close()
            raise


def configuration(workers):
    config = json.loads(CONFIG.read_text())
    previous = json.loads((INITIAL_RUN / 'resolved_config.json').read_text())
    for key in ('clip', 'target_kl', 'gamma', 'gae_lambda', 'ppo_epochs', 'learning_rate',
                'entropy_coefficient', 'legality_coefficient', 'bc_logstd'):
        config[key] = previous[key]
    config.update(workers=workers, rollout=BATCH // workers, sequence=BATCH // workers, burn_in=0,
                  hidden=128, imitation_coefficient=.05, ppo_steps=BUDGET)
    return config


def train(out, config):
    require_gpu()
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    source = config['candidate_recovery']
    model, state = load(source, 'cuda')
    assert model.hidden == 128 and state['steps'] == 8192
    optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
    for item in ('actor.weight', 'rnn.weight_ih_l0'):
        assert torch.isfinite(model.state_dict()[item]).all()
    initial_actor = model.actor.weight.detach().cpu().clone()
    initial_rnn = model.rnn.weight_ih_l0.detach().cpu().clone()
    episodes = []
    files = sorted(DEMOS.glob('*.npz'))
    for path in files:
        with np.load(path) as data:
            episodes.append(dict(data.items()))
    assert episodes
    out.mkdir(parents=True, exist_ok=False)
    protocol = dict(config=config, baseline_sha256=digest(source), source_steps=state['steps'],
                    target_actor_samples=SAMPLE_TARGET, critic_warmup=CRITIC_WARMUP,
                    training_seed_base=TRAIN_BASE, eval_seeds=EVAL_BASE, eval_layouts_per_group=12,
                    no_other_ai=True, all_weapons_disabled=True,
                    dataset_hashes={p.name: digest(p) for p in files}, entry_sha256=digest(__file__))
    write_json(out/'protocol.json', protocol)
    signature = digest(out/'protocol.json')
    shadow = deepcopy(model).cpu().eval()
    geometry = StationEnv(config)
    guard = DestinationGuard(geometry.guard, config['boundary']['arrival_clearance_m'])
    start, actor_samples, actor_batches, override_samples = 0, 0, 0, 0
    pool = StationPool(config)
    try:
        rows = pool.initial
        hidden = torch.zeros(config['workers'], config['hidden'])
        while start < BUDGET and actor_samples < SAMPLE_TARGET:
            shadow.load_state_dict(model.state_dict())
            roll, bootstrap, rows, hidden, finished = collect_rollout(
                config, pool, rows, shadow, hidden, BATCH)
            warmup = start < CRITIC_WARMUP
            actual = int(np.count_nonzero(roll['active']))
            metrics = optimize(model, optimizer, config, roll, bootstrap, guard, episodes, warmup)
            start += BATCH
            actor_samples += 0 if warmup else actual
            actor_batches += int(not warmup)
            override_samples += BATCH - actual
            ledger = dict(online_decisions=start, budget=BUDGET, actor_samples=actor_samples,
                          non_actor_samples=override_samples, actor_batches=actor_batches,
                          critic_warmup_decisions=CRITIC_WARMUP, replayed_demos=len(episodes),
                          gpu=torch.cuda.get_device_name(), **metrics)
            save(out/'last.pt', model, config, signature, steps=start, actor_samples=actor_samples,
                 actor_batches=actor_batches, source=source, stage='online_unarmed_ppo')
            write_json(out/'progress.json', ledger)
            with (out/'episodes.jsonl').open('a') as stream:
                stream.writelines(json.dumps(item, allow_nan=False)+'\n' for item in finished)
            print(json.dumps(ledger), flush=True)
    finally:
        pool.close()
    actor_delta = float((model.actor.weight.detach().cpu()-initial_actor).abs().max())
    rnn_delta = float((model.rnn.weight_ih_l0.detach().cpu()-initial_rnn).abs().max())
    assert actor_samples and actor_delta > 0 and rnn_delta > 0
    write_json(out/'training.json', dict(**ledger, actor_weight_delta=actor_delta, rnn_weight_delta=rnn_delta,
                                        target_reached=actor_samples >= SAMPLE_TARGET,
                                        checkpoint_sha256=digest(out/'last.pt')))


def evaluate_case(job):
    config, out, group, seed, side, variant = job
    torch.set_num_threads(1)
    file = config['candidate_recovery'] if variant == 'baseline' else out/'last.pt'
    model, _ = load(file)
    arena = StationEnv(config)
    try:
        row = arena.reset(group, seed, side)
        first_hash = hashlib.sha256(row['obs'].tobytes()).hexdigest()
        trace = []
        hidden = torch.zeros(1, model.hidden)
        while not row.get('done'):
            obs = row['obs']
            with torch.inference_mode():
                dist, _, hidden = model(torch.from_numpy(obs)[None, None], hidden)
            goal = decode(dist.mean[0, 0].numpy(), obs)
            trace.append(dict(t=arena.steps, xy=arena.position(), proposal=goal.tolist()))
            row = arena.step(goal)
        result = dict(variant=variant, spawn=arena.spawn, heading=arena.heading, start_s=arena.start,
                      first_observation_sha256=first_hash, **row['episode'])
        write_json(out/'eval'/f'{group}-{seed}-{side}-{variant}.json', dict(result=result, trace=trace))
        return result
    finally:
        arena.close()


def evaluate(out, workers):
    protocol = json.loads((out/'protocol.json').read_text())
    config = protocol['config']
    assert protocol['baseline_sha256'] == digest(config['candidate_recovery'])
    assert protocol['entry_sha256'] == digest(__file__)
    assert json.loads((out/'training.json').read_text())['checkpoint_sha256'] == digest(out/'last.pt')
    jobs = [(config, out, group, seed, side, variant)
            for group, base in zip(('adjacent','regular'), protocol['eval_seeds'])
            for seed in range(base, base+protocol['eval_layouts_per_group'])
            for side in ('red','blue') for variant in ('baseline','online')]
    (out/'eval').mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = []
        for row in pool.map(evaluate_case, jobs):
            results.append(row)
            if len(results)%12 == 0:
                print('evaluated', len(results), '/', len(jobs), flush=True)

    for baseline, online in zip(results[::2], results[1::2]):
        for key in ('seed', 'side', 'group', 'spawn', 'heading', 'start_s', 'first_observation_sha256'):
            assert baseline[key] == online[key], (baseline, online)
    write_json(out/'eval_results.json', results)
    summary = {}
    for group in ('adjacent','regular'):
        pairs = [(a,b) for a,b in zip(results[::2], results[1::2]) if a['group'] == group]
        summary[group] = dict(conditions=len(pairs), baseline=sum(a['passed'] for a,b in pairs),
                              online=sum(b['passed'] for a,b in pairs),
                              added=sum(not a['passed'] and b['passed'] for a,b in pairs),
                              lost=sum(a['passed'] and not b['passed'] for a,b in pairs))
    write_json(out/'comparison.json', summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('train','evaluate'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=16)
    args = parser.parse_args()
    if args.stage == 'train':
        if args.workers not in (4,8,16):
            parser.error('training workers must be 4, 8 or 16')
        train(args.out, configuration(args.workers))
    else:
        evaluate(args.out, args.workers)


if __name__ == '__main__':
    main()
