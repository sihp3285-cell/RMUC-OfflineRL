"""Integrated drills and full games; the actor boundary takes protocol vectors only."""
import math
import time
from collections import Counter
from pathlib import Path
import numpy as np
from rm_rl.continuous.env import Executor, privileged, sentry
from rm_rl.continuous_scratch.boundary import Boundary, localization
from rm_rl.continuous_scratch.geometry import Geometry
from rm_rl.waypoint import protocol27 as protocol
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from rm_rl.waypoint.research_run import CheckedRunner
from .common import Observations, patch_search, setup
from .scenarios import specification, draw_family, zone, near_zone
from .objectives import Audit, reward, potential


class Env:
    def __init__(self, c):
        self.c = c; self.match = None
        setup(c)
        from rmuc_arena.engine import arena_map
        self.guard = Geometry(arena_map('rmuc2027'))
        sdk = str(Path(c['app']) / 'rmuc_arena')
        self.executors = {side: Executor(c['baseline'], sdk, side) for side in ('red', 'blue')}
        for executor in self.executors.values():
            patch_search(executor.module, c['local_search_rad_s'])
        self.runners = {p: CheckedRunner(p, sdk) for p in set([c['baseline'], *c['opponents'].values()])}

    def reset(self, seed, side, phase, family=None, opponent=None, teammate=None, horizon=None):
        from rmuc_arena.engine import Match
        from rmuc_arena.models import mirrored_lineups
        self.seed, self.side, self.phase = seed, side, phase
        self.other = 'blue' if side == 'red' else 'red'
        self.rng = np.random.default_rng(seed)
        drawn, length = draw_family(self.rng, phase)
        self.family = family or drawn
        self.horizon = horizon or (420 if self.family == 'full' else length)
        self.opponent = opponent or c_choice(self.rng, self.c['training_opponents'])
        self.teammate = teammate or (self.c['baseline'] if self.rng.random() < .8 else self.c['opponents']['opus_guard'])
        self.spec = None if self.family == 'full' else specification(self.guard, seed, side, self.family)
        options = dict(seed=seed, duration=420, map_name='rmuc2027',
                       lineups=mirrored_lineups(self.c['lineup'], '2027'),
                       training_scenario=None if self.spec is None else {'robots': self.spec['robots']})
        if self.match is None:
            self.match = Match(**options)
        else:
            self.match.reset(**options)
        self.transport = Observations(self.match, [(side, [7]), (side, [1, 3, 4, 6]), (self.other, [1, 3, 4, 6, 7])])
        self.executor = self.executors[side]
        self.ally = self.runners[self.teammate]
        self.enemy = self.runners[self.c['opponents'][self.opponent]]
        self.command = Boundary(self.c['hysteresis'], self.c['boundary'])
        self.states = [None, None, None]; self.foe_memory = {}
        if hasattr(self, 'target_goal'):
            del self.target_goal
        self.frame = self.match.snapshot(); self.goal = None
        self.preparation_s = 0.; self.preparation_attempts = 0
        if self.spec and self.spec['hp_target'] is not None:
            # Clear ground geometry does not certify a muzzle-to-armour ray.
            # Reject non-shootable preparation layouts, deterministically and
            # identically for all policies; never forge the requested HP.
            for attempt in range(12):
                self.preparation_attempts = attempt + 1
                if attempt:
                    self.spec = specification(self.guard, seed + 3000009 * attempt, side, self.family)
                    options['training_scenario'] = {'robots': self.spec['robots']}
                    self.match.reset(**options)
                    self.transport = Observations(self.match, [(side, [7]), (side, [1, 3, 4, 6]), (self.other, [1, 3, 4, 6, 7])])
                    self.frame = self.match.snapshot()
                try:
                    self._injure(self.spec['hp_target']); break
                except RuntimeError:
                    if attempt == 11: raise
        self.sensor = ProtocolAdapter(RadarConfig(**self.c['sensor']), side, seed + 193)
        self.features = self.sensor.observe(self.frame)
        startup = self.frame['time']
        while localization(self.features) is None and self.frame['time'] - startup < 3.:
            self.match.step({}); self.frame = self.match.snapshot()
            self.features = self.sensor.observe(self.frame)
        if localization(self.features) is None:
            raise TimeoutError('No real received self localization after startup')
        self.start = float(self.frame['time']); self.wall = time.monotonic()
        self.audit = Audit(self.frame, side, self.match.arena, self.start)
        self.terms = Counter(); self.last_active = False; self.steps = 0
        self.initial_hp = sentry(self.frame, side)['hp']
        self.initial_target_hp = next(r['hp'] for r in self.frame['robots'] if r['team'] == self.other and int(r['slot']) == 7)
        self.initial_damage = sentry(self.frame, side)['damage']
        return self.observation()

    def _injure(self, target):
        """Damage via normal visibility, weapon, heat and collision mechanics."""
        module = self.executor.module
        memory = {}
        for _ in range(100):
            a = sentry(self.frame, self.side)
            if a['hp'] / a['max_hp'] <= target:
                self.preparation_s = self.frame['time']
                return
            foe = sentry(self.frame, self.other)
            obs = self.match.observation(self.other, [7])
            obs['enemies'] = [r for r in obs['enemies'] if int(r['slot']) == 7]
            ctx = module.Context(obs, memory)
            fields = module.weapon(foe, ctx, reach=10, structures=False, drones_too=False)
            action = module.action(move=(0., 0.), **fields)
            commands = {self.other: {'7': action}}
            for _ in range(2): self.match.step(commands)
            self.frame = self.match.snapshot()
            if not sentry(self.frame, self.side)['alive']:
                raise RuntimeError('Injury preparation killed the sentry')
        raise RuntimeError(f'Could not physically produce HP deficit: seed={self.seed}, hp={a["hp"]}')

    def observation(self):
        active = localization(self.features) is not None and protocol.value(self.features, 'ally.7.alive') != 0
        if not active:
            self.goal = None; self.command.filter.current = None; self.command.filter.pending = None
        reset = not active or not self.last_active
        self.last_active = active
        return dict(obs=self.command.vector(self.features, float(self.frame['time'])),
                    privileged=privileged(self.frame, self.side), rnn_reset=reset, decision_active=active)

    def _commands(self):
        controlled, team_obs, foe_obs = self.transport.get()
        self.executor.goal = self.goal if localization(self.features) is not None else None
        ours, self.states[0] = self.executor.act(controlled, self.states[0])
        if self.family == 'chase':
            team = {}
            # A moving exercise opponent, not a tactical teacher or actor input.
            target = sentry(self.frame, self.other)
            xy = np.array(canonical_xy(target['x'], target['y'], self.side))
            ego = np.array(canonical_xy(sentry(self.frame, self.side)['x'], sentry(self.frame, self.side)['y'], self.side))
            if not hasattr(self, 'target_goal') or self.frame['time'] >= self.next_retarget or math.dist(xy, self.target_goal) < .5:
                self.target_goal = self.guard.next_target(xy, ego, self.rng)
                self.next_retarget = self.frame['time'] + float(self.rng.uniform(4., 8.))
            mod = self.executor.module
            ctx = mod.Context(foe_obs, self.foe_memory)
            fields = mod.drive(target, canonical_xy(*map(float, self.target_goal), self.side), foe_obs, self.foe_memory, .4)
            fields.update(mod.weapon(target, ctx, reach=10, structures=False, drones_too=False))
            enemy = {'7': mod.action(**fields)}
        else:
            team, self.states[1] = self.ally.act(team_obs, self.states[1])
            enemy, self.states[2] = self.enemy.act(foe_obs, self.states[2])
            if self.spec and self.spec['pressure']:
                target = sentry(self.frame, self.other); mod = self.executor.module
                ctx = mod.Context(foe_obs, self.foe_memory)
                # Opponent pressure task, using actual public map geometry.
                home = zone(self.match.arena, self.side, 'central')
                fields = mod.drive(target, (home['x'], home['y']), foe_obs, self.foe_memory, .3)
                fields.update(mod.weapon(target, ctx, reach=10))
                enemy = {str(k): v for k, v in enemy.items()}; enemy['7'] = mod.action(**fields)
            elif self.family == 'supply' and self.frame['time'] - self.start < 12.:
                # The preparation shooter disengages; health is not reset or healed.
                enemy = {str(k): v for k, v in enemy.items()}
                enemy['7'] = self.executor.module.action(move=(0., 0.), fire=False)
        own = {str(k): v for k, v in team.items() if str(k) in ('1', '3', '4', '6')}
        own.update({str(k): v for k, v in ours.items() if str(k) == '7'})
        return {self.side: own, self.other: enemy}

    def step(self, proposed, trace=False):
        before_decision = self.frame
        active = localization(self.features) is not None and protocol.value(self.features, 'ally.7.alive') != 0
        self.goal = self.command.apply(self.features, proposed, self.frame['time'], self.guard) if active else None
        boundary = dict(self.command.last) if active else None
        if boundary:
            boundary['effective_invalid'] = self.goal is not None and not self.guard.valid(self.goal)
        total = 0.; terminated = False
        physical = None if self.goal is None else canonical_xy(*map(float, self.goal), self.side)
        recorder = getattr(self, '_motion_recorder', None) if trace else None
        groups = []
        for i in range(self.c['decision_ticks'] // 2):
            before = self.frame
            cmds = self._commands()
            if recorder:
                group = recorder(before, cmds)
            for _ in range(2):
                self.match.step(cmds)
                if self.match.status == 'finished': break
            self.frame = self.match.snapshot()
            dt = self.frame['time'] - before['time']
            if recorder:
                group.update(recorder(self.frame), dt=dt)
                groups.append(group)
            terminated = self.match.status == 'finished'
            terms = reward(before, self.frame, self.side, self.match.arena, 1., boundary if i == 0 else None, dt, terminated)
            self.terms.update(terms); total += sum(terms.values())
            self.audit.update(before, self.frame, physical, boundary if i == 0 else None)
            self.features = self.sensor.observe(self.frame)
            if terminated: break
        dt = self.frame['time'] - before_decision['time']
        correction = (self.c['gamma'] ** dt - 1.) * (0. if terminated else potential(self.frame, self.side, self.match.arena))
        total += correction; self.terms['readiness'] += correction
        truncated = not terminated and self.frame['time'] - self.start >= self.horizon - 1e-7
        self.steps += 1
        out = {**self.observation(), 'reward': total, 'done': terminated or truncated,
               'terminated': terminated, 'truncated': truncated, 'decision_active': active, 'action_family': self.family}
        if trace:
            r = sentry(self.frame, self.side)
            out['trace'] = dict(time=self.frame['time'], position=list(canonical_xy(r['x'], r['y'], self.side)),
                hp=r['hp'], ammo=r['ammo'], alive=r['alive'], damage=r['damage'],
                raw_goal=np.asarray(proposed).tolist(), goal=None if self.goal is None else self.goal.tolist(),
                boundary=boundary, outpost=self.frame['positions'][self.side + '_outpost'],
                received_fields={name: dict(value=protocol.value(self.features, name),
                    valid=bool(self.features[3*index+1]), age_s=float(self.features[3*index+2]*5))
                    for name,index in protocol.FIELD_INDEX.items()
                    if name.endswith(('.x','.y','.hp','.allowance')) or '_control_' in name},
                ground_truth_for_audit=[dict(team=e['team'],slot=e['slot'],hp=e['hp'],alive=e['alive'],
                    xy=list(canonical_xy(e['x'],e['y'],self.side))) for e in self.frame['robots'] if int(e['slot']) in (1,3,4,7)])
        if recorder:
            out['trace']['motion_groups'] = groups
        if out['done']:
            out['episode'] = self.summary()
        return out

    def summary(self):
        self.transport.verify()
        result = self.audit.finish(self.frame)
        r = sentry(self.frame, self.side)
        result.update(seed=self.seed, side=self.side, phase=self.phase, family=self.family,
            opponent=self.opponent, teammate=self.teammate, preparation_s=self.preparation_s, preparation_attempts=self.preparation_attempts,
            initial_hp=self.initial_hp, initial_ammo=None if self.spec is None else self.spec['robots'][self.side + '-7']['ammo'],
            final_hp=r['hp'], final_ammo=r['ammo'], reward_terms=dict(self.terms), return_total=sum(self.terms.values()),
            wall_s=time.monotonic() - self.wall, engine_hash=self.frame['engine_hash'], rules_hash=self.frame['rules_hash'],
            finished=self.frame['status'] == 'finished', winner=self.frame.get('winner'))
        return result

    def close(self):
        if self.match: self.match.close()


def c_choice(rng, values):
    return values[int(rng.integers(len(values)))]
