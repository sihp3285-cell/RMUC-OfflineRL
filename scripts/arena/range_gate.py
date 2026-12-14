"""In-memory firing-distance gate for the controlled sentry only.

Distances are horizontal target-centre distances at selection time. Intercept
prediction may aim beyond the current centre; projectiles remain native Arena
physics. No enemy/ally controller or on-disk strategy is changed.
"""
import math
from collections import Counter


VARIANTS = {'legacy10': (10., False), 'capped10': (10., True), 'capped7': (7., True)}


def install(module, team, variant, *, allow_drones=True):
    """Gate one team, or both teams when team is None.

    Historical callers retain their original drone behaviour. New ground-only
    experiments explicitly pass allow_drones=False and record that contract.
    """
    cap, structures_capped = VARIANTS[variant]
    enemy, drone, structure, weapon = module.enemy_target, module.drone_target, module.structure_target, module.weapon
    counts = Counter(); selected = [None]
    def controlled(robot):
        return team is None or robot['team'] == team
    def distance(robot, target):
        return math.hypot(robot['x'] - target['x'], robot['y'] - target['y'])
    def record(robot, target, kind):
        selected[0] = dict(kind=kind, distance_m=distance(robot, target))
    def ground(robot, ctx, reach):
        if not controlled(robot): return enemy(robot, ctx, reach)
        best = None
        for e in ctx.obs['enemies']:
            if not allow_drones and (e.get('role') == 'aerial' or e.get('slot') in (6, '6')):
                continue
            if not e['alive'] or not e.get('targetable', True) or e.get('invulnerable'): continue
            d = distance(robot, e)
            if d <= min(reach, cap) and (best is None or (d, e['hp']) < best[0]) and module.ballistic_reachable(robot, e):
                best = ((d, e['hp']), e)
        if best is None: return None
        record(robot, best[1], 'robot')
        return module.intercept(robot, best[1])
    def aerial(robot, ctx, reach=5.):
        if controlled(robot) and not allow_drones:
            return None
        target = drone(robot, ctx, min(reach, cap) if controlled(robot) else reach)
        if controlled(robot) and target is not None: record(robot, target, 'drone')
        return target
    def building(robot, ctx):
        if not controlled(robot): return structure(robot, ctx)
        if not structures_capped:
            target = structure(robot, ctx)
            if target is not None: record(robot, target, target.get('kind', 'structure'))
            return target
        outpost = ctx.hostile_outpost()
        if outpost and distance(robot, outpost) <= cap and module.ballistic_reachable(robot, outpost):
            record(robot, outpost, 'outpost'); return outpost
        if ctx.enemy_base_vulnerable():
            base = dict(ctx.obs['bases'][ctx.enemy], kind='base')
            if distance(robot, base) <= cap and module.ballistic_reachable(robot, base):
                record(robot, base, 'base'); return base
        return None
    def fire(robot, ctx, **kwargs):
        if not controlled(robot): return weapon(robot, ctx, **kwargs)
        if not allow_drones:
            kwargs['drones_too'] = False
        selected[0] = None
        shot = weapon(robot, ctx, **kwargs)
        counts['control_cycles'] += 1
        if selected[0] is not None:
            item = selected[0]; d = item['distance_m']; kind = item['kind']
            counts['target_cycles.' + kind] += 1
            counts['selected_max_m'] = max(counts['selected_max_m'], d)
            if shot.get('fire'):
                counts['fire_requests'] += 1; counts['fire_requests.' + kind] += 1
                counts['fire_max_m'] = max(counts['fire_max_m'], d)
                counts['fire_over_7m'] += d > 7. + 1e-8
                if (structures_capped or kind in ('robot', 'drone')) and d > cap + 1e-8:
                    raise AssertionError('Distance-gated firing request exceeds cap')
        return shot
    module.enemy_target, module.drone_target, module.structure_target, module.weapon = ground, aerial, building, fire
    return counts
