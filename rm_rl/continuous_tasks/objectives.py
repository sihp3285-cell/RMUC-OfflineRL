"""Evaluator/reward truth is deliberately separate from protocol actor inputs."""
import math
from collections import Counter
from rm_rl.continuous.env import sentry
from .scenarios import near_zone, zone


def readiness(robot):
    if not robot['alive']:
        return 0.
    return .8 * min(1., robot['hp'] / max(1., robot['max_hp'])) + .25 * min(1., robot['ammo'] / 120.)


def need(robot):
    hp = robot['hp'] / max(1., robot['max_hp'])
    return max(max(0., (.65 - hp) / .65), max(0., (40 - robot['ammo']) / 40.))


def potential(frame, side, arena):
    r = sentry(frame, side)
    if not r['alive']:
        return 0.
    xy = (r['x'], r['y'])
    home = [zone(arena, side, k) for k in ('central', 'outpost')]
    other = 'blue' if side == 'red' else 'red'
    foes = [e for e in frame['robots'] if e['team'] == other and e['alive'] and int(e['slot']) in (1, 3, 4, 7)]
    threatened = frame['positions'][side + '_outpost']['controller'] == other or any(
        near_zone((e['x'], e['y']), z, 3.) for e in foes for z in home)
    healing = [zone(arena, side, 'supply')]
    if frame['positions'][side + '_outpost']['controller'] == side:
        healing += home
    distance = min(math.dist(xy, (z['x'], z['y'])) for z in healing)
    deficit = need(r)
    score = readiness(r) - .8 * deficit * min(1., distance / 18.)
    if threatened:
        score -= .6 * min(1., min(math.dist(xy, (z['x'], z['y'])) for z in home) / 15.)
    elif foes:
        score -= .3 * (1. - deficit) * min(1., min(math.dist(xy, (e['x'], e['y'])) for e in foes) / 20.)
    return score


def reward(before, after, side, arena, gamma, boundary, dt, terminal):
    a, b = sentry(before, side), sentry(after, side)
    other = 'blue' if side == 'red' else 'red'
    p = before['positions'][side + '_outpost']
    control = float(p['controller'] == side) - 1.5 * float(p['controller'] == other)
    # Exact gamma-consistent potential differences telescope. Dying/respawning,
    # spending ammo to refill, and repeatedly entering supply cannot mint a bonus.
    phi_after = 0. if terminal else potential(after, side, arena)
    team = lambda f: f['teams'][side]['attack_damage'] - f['teams'][other]['attack_damage']
    result = dict(damage=3. * (math.tanh(b['damage'] / 6000.) - math.tanh(a['damage'] / 6000.)),
                  team_damage=math.tanh(team(after) / 20000.) - math.tanh(team(before) / 20000.),
                  control=control * dt / 120.,
                  death=-.3 * bool(a['alive'] and not b['alive']),
                  readiness=gamma ** dt * phi_after - potential(before, side, arena))
    # A small opportunity cost after recovery; no cost for necessary recovery,
    # cooling, or actually defending the supply area against nearby enemies.
    ready = a['alive'] and a['hp'] >= .85*a['max_hp'] and a['ammo'] >= 100 and a['heat'] < .5*max(1,a['max_heat'])
    nearby_enemy = any(e['team']==other and e['alive'] and int(e['slot']) in (1,3,4,7)
                       and math.dist((a['x'],a['y']),(e['x'],e['y'])) < 10. for e in before['robots'])
    result['unneeded_supply'] = -.002*dt*bool(ready and not nearby_enemy and near_zone((a['x'],a['y']),zone(arena,side,'supply')))
    if boundary:
        result['coordinate'] = -.01 * boundary['raw_invalid'] - .02 * boundary['unresolved'] - .005 * boundary['correction_m']
    if terminal:
        result['terminal'] = 0. if after.get('winner') is None else (5. if after['winner'] == side else -5.)
    return result


class Audit:
    def __init__(self, frame, side, arena, start):
        from rm_rl.waypoint.defense_audit import DefenseAudit
        self.side, self.arena, self.start = side, arena, start
        self.stats = Counter(); self.defense = DefenseAudit(); self.episode_need = None
        self.recoveries = []; self.last_alive = sentry(frame, side)['alive']
        self.initial_damage = sentry(frame, side)['damage']
        self.cells = set(); self.goal_cells = set(); self.last_goal = None

    def update(self, before, after, goal, boundary):
        side = self.side; other = 'blue' if side == 'red' else 'red'
        a, b = sentry(before, side), sentry(after, side)
        t, dt = before['time'] - self.start, after['time'] - before['time']
        self.stats['duration_s'] += dt
        self.stats['deaths'] += bool(a['alive'] and not b['alive'])
        home = [zone(self.arena, side, k) for k in ('central', 'outpost')]
        at_home = lambda p, margin=0.: p is not None and any(near_zone(p, z, margin) for z in home)
        own_xy = (a['x'], a['y']); supply = zone(self.arena, side, 'supply')
        foes = [r for r in before['robots'] if r['team'] == other and r['alive'] and int(r['slot']) in (1, 3, 4, 7)]
        p = before['positions'][side + '_outpost']; enemy = p['controller'] == other
        danger = enemy or any(at_home((r['x'], r['y']), 3.) for r in foes)
        covered = any(r['team'] == side and r['alive'] and int(r['slot']) in (1, 3, 4, 7) and at_home((r['x'], r['y'])) for r in before['robots'])
        self.defense.update(t, dt, enemy_control=enemy, enemy_full=enemy and p['control'] == 'full',
            own_full=p['controller'] == side and p['control'] == 'full', own_temporary=p['controller'] == side and p['control'] == 'temporary',
            danger=danger, alive=a['alive'], home_goal=at_home(goal, 1.), home_arrival=at_home(own_xy), covered=covered,
            advance_goal=goal is not None and near_zone(goal, zone(self.arena, other, 'central'), 1.))
        if a['alive']:
            self.stats['alive_time_s'] += dt
            self.stats['damage_taken_hp_proxy'] += max(0., a['hp']-b['hp'])
            self.stats['overheat_s'] += dt*bool(a['max_heat']>0 and a['heat']>=.95*a['max_heat'])
            self.cells.add((int(a['x']), int(a['y'])))
            if b['alive']:
                self.stats['path_length_m'] += math.dist(own_xy, (b['x'], b['y']))
            gain = max(0., b['damage'] - a['damage'])
            at_supply = near_zone(own_xy, supply)
            self.stats['supply_time_s'] += dt * at_supply
            self.stats['unneeded_supply_s'] += dt * (at_supply and a['hp'] / a['max_hp'] >= .85 and a['ammo'] >= 100)
            self.stats['supply_damage'] += gain * at_supply
            moving = math.hypot(a['vx'], a['vy']) > .2
            moving_foe = any(math.hypot(e['vx'], e['vy']) > .2 and math.dist(own_xy, (e['x'], e['y'])) < 10. for e in foes)
            self.stats['moving_engagement_damage'] += gain * (moving and moving_foe)
            if goal is not None:
                self.goal_cells.add((int(goal[0]), int(goal[1])))
                self.stats['goal_switches'] += self.last_goal is not None and math.dist(goal, self.last_goal) > .5
                self.last_goal = goal
                self.stats['stuck_cmd_s'] += dt * (math.dist(own_xy, goal) > 1. and math.hypot(a['vx'], a['vy']) < .1)
                self.stats['goal_present_s'] += dt
                self.stats['at_goal_s'] += dt * (math.dist(own_xy, goal) < .8)
            else:
                self.last_goal = None
            if self.episode_need is None and (a['hp'] / a['max_hp'] < .4 or a['ammo'] < 30):
                self.episode_need = dict(start=t, recovered=None, rejoined=None, ended=False,
                    hp=a['hp'] / a['max_hp'] < .4, ammo=a['ammo'] < 30)
            e = self.episode_need
            if e and e['recovered'] is None:
                recovered = (not e['hp'] or b['hp'] / b['max_hp'] >= .8) and (not e['ammo'] or b['ammo'] >= 100)
                if recovered and b['alive']:
                    e['recovered'] = t + dt
            elif e and e['rejoined'] is None:
                if not at_supply and (gain > 0 or at_home(own_xy)):
                    e['rejoined'] = t + dt; self.recoveries.append(e); self.episode_need = None
        if not b['alive'] and self.episode_need:
            self.episode_need['ended'] = True
            self.recoveries.append(self.episode_need); self.episode_need = None
        if not b['alive']: self.last_goal = None
        if boundary:
            self.stats['active_decisions'] += 1
            for k in ('raw_invalid', 'projected', 'unresolved', 'effective_invalid'):
                self.stats[k] += boundary.get(k, False)

    def finish(self, frame):
        s = dict(self.stats); s.update(self.defense.finish())
        if self.episode_need:
            self.recoveries.append(self.episode_need); self.episode_need = None
        recovered = [e for e in self.recoveries if e['recovered'] is not None]
        s['recovery_needs'] = len(self.recoveries); s['recovery_successes'] = len(recovered)
        s['recovery_success_rate'] = len(recovered) / len(self.recoveries) if self.recoveries else None
        s['rejoin_successes'] = sum(e['rejoined'] is not None for e in self.recoveries)
        s['recovery_mean_s'] = sum(e['recovered'] - e['start'] for e in recovered) / len(recovered) if recovered else None
        s['damage_dealt'] = sentry(frame, self.side)['damage'] - self.initial_damage
        s['damage_dealt_per_alive_min'] = s['damage_dealt'] * 60 / max(1., s.get('alive_time_s', 0))
        s['win'] = float(frame['status'] == 'finished' and frame.get('winner') == self.side)
        for k in ('raw_invalid', 'projected', 'unresolved', 'effective_invalid'):
            s[k] = self.stats[k] / max(1, self.stats['active_decisions'])
        s['unresolved_recovery_needs'] = len(self.recoveries) - len(recovered)
        s['recovery_events'] = self.recoveries
        s['visited_metre_cells'] = len(self.cells); s['goal_metre_cells'] = len(self.goal_cells)
        return s
