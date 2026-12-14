"""Retain native target priorities within a common 7m/ground-only permission.

Every weapon gets a per-shooter filtered observation. Tactical act/decide still
sees the complete native observation. Final action certification fails closed
if a strategy emits an untraceable fire command.
"""
from collections import Counter
import copy
import math


def gap(robot, target):
    return math.hypot(robot['x']-target['x'], robot['y']-target['y'])


def install(module):
    if hasattr(module, '_specialist7_weapon_audit'): raise ValueError('Weapon gate already installed')
    audit = Counter(); recent = {}; current = [None]
    original_weapon = module.weapon

    def mark(robot, target):
        state = current[0]
        if state is None or target is None: return
        identity = target.get('id')
        match = next((e for e in state['enemies'] if identity is not None and e.get('id') == identity), None)
        if match is None and target.get('slot') is not None:
            match = next((e for e in state['enemies'] if e.get('slot') == target['slot'] and e.get('team') == target.get('team')), None)
        if match is not None:
            state['selected'] = dict(kind='robot', id=match.get('id'), team=match.get('team'),
                                     slot=match.get('slot'), x=match['x'], y=match['y'])
        elif target.get('kind') == 'base' and gap(robot, state['base']) <= 7.:
            state['selected'] = dict(kind='base', x=state['base']['x'], y=state['base']['y'])

    # Native target selectors and custom ballistic solvers are both observed.
    for name in ('enemy_target', 'intercept', 'aim_at', 'aim_pitch', 'ballistic_reachable',
                 'firing_solution', 'max_shot_clear'):
        original = getattr(module, name, None)
        if not callable(original): continue
        if name == 'enemy_target':
            def selector(robot, ctx, reach, _original=original):
                result = _original(robot, ctx, min(reach, 7.)); mark(robot, result); return result
            setattr(module, name, selector)
        else:
            def observed(robot, target, *args, _original=original, **kwargs):
                mark(robot, target); return _original(robot, target, *args, **kwargs)
            setattr(module, name, observed)

    def weapon(robot, ctx, *args, **kwargs):
        if robot.get('role') == 'aerial': return original_weapon(robot, ctx, *args, **kwargs)
        safe = copy.copy(ctx); safe.obs = dict(ctx.obs)
        enemies = [e for e in ctx.obs['enemies'] if e.get('role') != 'aerial' and e.get('slot') not in (6, '6') and gap(robot, e) <= 7.]
        slots=getattr(module,'_specialist_target_slots',None)
        if slots is not None:enemies=[e for e in enemies if int(e['slot']) in slots]
        safe.obs['enemies'] = enemies; safe.obs['enemy_drones'] = []
        if hasattr(safe, '_structure_target'): delattr(safe, '_structure_target')
        state = dict(time=float(ctx.time), enemies=enemies, base=ctx.obs['bases'][ctx.enemy], selected=None)
        previous = current[0]; current[0] = state
        hostile = ctx.hostile_outpost; vulnerable = ctx.enemy_base_vulnerable
        def outpost():
            result = hostile()
            if result is None or gap(robot, result) > 7.: return None
            state['selected'] = dict(kind='outpost', x=result['x'], y=result['y'])
            return result
        def base():
            valid = gap(robot, state['base']) <= 7. and vulnerable()
            if valid: state['selected'] = dict(kind='base', x=state['base']['x'], y=state['base']['y'])
            return valid
        safe.hostile_outpost = outpost; safe.enemy_base_vulnerable = base
        kwargs['drones_too'] = False
        if slots is not None:kwargs['structures']=False
        if args: args = (min(float(args[0]), 7.), *args[1:])
        else: kwargs['reach'] = min(float(kwargs.get('reach', 7.)), 7.)
        try:
            result = original_weapon(robot, safe, *args, **kwargs)
            selected = state['selected']
            if result.get('fire') and selected is None:
                raise RuntimeError('Unattributed weapon fire: ' + getattr(module,'__name__',type(module).__name__))
            recent[robot['id']] = dict(time=state['time'], selected=selected)
            return result
        finally:
            current[0] = previous
    module.weapon = weapon
    module._specialist7_weapon_audit = dict(counts=audit, recent=recent)
    return audit


def certify(module, frame, actions, team):
    state = module._specialist7_weapon_audit; audit = state['counts']
    for robot in frame['robots']:
        command = actions.get(str(robot['slot'])) if robot['team'] == team else None
        if command is None or robot.get('role') == 'aerial': continue
        audit['control_cycles'] += 1
        if not command.get('fire'): continue
        record = state['recent'].get(robot['id'])
        if record is None or abs(record['time']-frame['time']) > 1e-7 or record['selected'] is None:
            raise RuntimeError('Fire bypassed the audited weapon entry: ' + robot['id'])
        target = record['selected']; distance = gap(robot, target)
        if target.get('slot') in (6, '6') or distance > 7.+1e-8:
            raise AssertionError('Ground firing contract violated')
        audit['fire_requests'] += 1; audit['fire_requests.'+target['kind']] += 1
        audit['fire_max_m'] = max(audit['fire_max_m'], distance)
    return dict(audit)
