"""Counterfactual drill starts are engine-supported positions/ammo only.

Health deficits are produced by actual simulated hits, never by editing frames.
No scenario descriptor, goal or target identity is supplied to the actor.
"""
import math
import numpy as np
from rm_rl.waypoint.radar import canonical_xy

FAMILIES = ('defense', 'supply', 'multi', 'chase')


def zone(arena, team, kind):
    return next(z for z in arena['zones'] if z['id'] == team + '_' + kind)


def near_zone(point, z, margin=0.):
    from sdk import point_in_polygon
    if z.get('polygon') and point_in_polygon(*point, z['polygon']):
        return True
    return math.dist(point, (z['x'], z['y'])) <= z.get('radius', .5) + margin


def random_near(guard, rng, center, lo=0., hi=3.):
    for _ in range(2000):
        a = rng.uniform(-math.pi, math.pi)
        p = np.asarray(center) + rng.uniform(lo, hi) * np.array([math.cos(a), math.sin(a)])
        if guard.valid(p):
            return p
    raise RuntimeError('No legal random start around zone')


def specification(guard, seed, side, family):
    rng = np.random.default_rng(seed)
    other = 'blue' if side == 'red' else 'red'
    # Sample in red-canonical space, then mirror BOTH positions and headings.
    own, foe = guard.pair(rng)
    if family == 'defense':
        own = random_near(guard, rng, (10.8, 7.5), 0., 5.)
        foe = random_near(guard, rng, (10.8, 7.5), 3., 7.)
    if family == 'supply':
        # A flat clear corridor permits real injury without terrain/aiming hacks.
        foe = own + (foe - own) / np.linalg.norm(foe - own) * 4.
    heading = math.atan2(foe[1] - own[1], foe[0] - own[0])
    if side == 'blue':
        heading = (heading + math.pi) % (2 * math.pi)
    robots = {}
    def put(team, slot, point, ammo, angle=0.):
        x, y = canonical_xy(*map(float, point), side)
        robots[f'{team}-{slot}'] = dict(x=x, y=y, heading=angle, aim=angle, ammo=ammo)
    deficit = ('hp', 'ammo', 'both')[seed % 3]
    own_ammo = 10 if family == 'supply' and deficit in ('ammo', 'both') else 300
    put(side, 7, own, own_ammo, heading)
    put(other, 7, foe, 300, heading + math.pi)
    if family == 'chase':
        for team in (side, other):
            for slot in (1, 3, 4, 6):
                robots[f'{team}-{slot}'] = dict(ammo=0)
    elif family in ('multi', 'defense'):
        for slot in (3, 4):
            p = random_near(guard, rng, foe, 1.5, 4.)
            put(other, slot, p, 180, heading + math.pi)
        covered = bool(seed % 2)
        for slot in (3, 4):
            center = (10.8, 7.5) if covered and family == 'defense' else own
            p = random_near(guard, rng, center, .8, 3.)
            put(side, slot, p, 180, heading)
    hp_target = float(rng.uniform(.2, .55)) if family == 'supply' and deficit in ('hp', 'both') else None
    return dict(robots=robots, hp_target=hp_target, deficit=deficit,
                target_slot=7, pressure=family == 'defense', family=family)


def draw_family(rng, phase):
    # Time-window lengths are accounted for when sampling episodes: divide desired
    # decision shares by horizons so long full games do not swamp short drills.
    shares = {'skills': [.30, .30, .20, .20, 0.],
              'mixed': [.10, .10, .50, .10, .20],
              'full': [.06, .06, .06, .02, .80]}[phase]
    horizons = {'skills': [100, 100, 100, 80, 420],
                'mixed': [140, 140, 180, 100, 420],
                'full': [120, 120, 150, 90, 420]}[phase]
    p = np.asarray(shares) / horizons
    i = int(rng.choice(5, p=p / p.sum()))
    return (*FAMILIES, 'full')[i], horizons[i]
