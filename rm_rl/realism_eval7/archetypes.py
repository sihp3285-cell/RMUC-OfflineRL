"""Generate contract-compliant heterogeneous opponent & teammate strategies for Arena 2027.

Each generated strategy inherits the audited SDK weapon/ballistic primitives from the
reference baseline so `CheckedRunner` and `specialist7.weapons.certify` enforce the exact
same 7m ground-only firing contract across all teams.
"""
from __future__ import annotations

from pathlib import Path


def _common_helpers() -> str:
    return '''
# ---- Realism Eval7 Tactical Archetype Overrides -------------------------------------------

def _own_world(team, cx, cy):
    """Convert canonical own-team coordinates (own base at x~0, enemy at x~28) to world XY."""
    return (float(cx), float(cy)) if team == 'red' else (28.0 - float(cx), 15.0 - float(cy))


def _find_hostile_sentry(ctx):
    for e in ctx.obs.get('enemies', []):
        if e.get('alive') and (e.get('role') == 'sentry' or str(e.get('slot')) == '7'):
            return e
    return None


def _team_hp_advantage(ctx):
    own_hp = sum(float(r.get('hp', 0.0)) for r in ctx.obs.get('robots', []) if r.get('alive') and r.get('role') != 'aerial')
    foe_hp = sum(float(e.get('hp', 0.0)) for e in ctx.obs.get('enemies', []) if e.get('alive') and e.get('role') != 'aerial')
    own_base = float(ctx.obs['bases'][ctx.team]['hp'])
    foe_base = float(ctx.obs['bases'][ctx.enemy]['hp'])
    return (own_hp - foe_hp) + 0.5 * (own_base - foe_base)


def _posture_update(robot, ctx, fields, shot, moving, goal, prefer_defense=False):
    threatened = ctx.time - robot.get('last_damage_time', -99) < 2.0
    if robot['hp'] < robot['max_hp'] * 0.5 and threatened:
        wanted = 'defense'
    elif shot and not moving:
        wanted = 'attack'
    elif moving and distance(robot, goal) > 3.5:
        wanted = 'move'
    else:
        wanted = 'defense' if prefer_defense else robot.get('posture', 'move')
    if wanted != robot.get('posture') and ctx.time >= (robot.get('posture_ready_at') or 0):
        fields['posture'] = wanted
    enhanced = wanted == 'defense' and robot['hp'] < robot['max_hp'] * 0.32 and threatened
    if bool(robot.get('posture_enhanced')) != enhanced and ctx.time >= (robot.get('posture_ready_at') or 0):
        fields['posture_enhanced'] = enhanced
'''


def _turtle_override() -> str:
    return _common_helpers() + '''
# Archetype 1: Turtle Lead-Control / Bait (龟缩控分诱敌型)
# Probes early, then refuses to feed into enemy half unless trailing in the final 75 seconds.

def infantry(robot, ctx):
    obs, team, enemy = ctx.obs, ctx.team, ctx.enemy
    fields = {}
    if obs['tick'] == 0:
        fields['profile'] = {'chassis': robot['chassis_profile'], 'weapon': robot['weapon_profile']}
    fields.update(ammo_fields(robot, ctx, 40, 150, 100, 180))
    if robot['weak'] or robot['hp'] < robot['max_hp'] * 0.48:
        fields.update(drive(robot, ctx.zone(team, 'supply'), obs, ctx.memory))
        fields.update(weapon(robot, ctx, reach=6.8, structures=False))
        return fields
    if ctx.time < 1.2:
        return fields

    trailing_late = (ctx.time >= 345.0 and _team_hp_advantage(ctx) < -150.0)
    opening_probe = (ctx.time < 38.0 and int(robot['slot']) == 3)
    upper = (int(robot['slot']) % 2 == 1)
    phase_shift = 1.1 * math.sin(ctx.time * 0.25 + int(robot['slot']))

    if trailing_late or opening_probe:
        goal = outpost_card_spot(ctx, enemy, 1 if upper else -1)
    elif not ctx.controls(f'{team}_outpost'):
        goal = ctx.zone(team, 'central')
    else:
        # Hold disciplined defensive ambush anchors inside own half (x=8.2..10.6 canonical)
        anchor_x = 9.4 + 0.8 * math.cos(ctx.time * 0.2 + int(robot['slot']))
        anchor_y = (10.6 if upper else 4.4) + phase_shift * 0.5
        goal = _own_world(team, anchor_x, anchor_y)

    fields.update(drive(robot, goal, obs, ctx.memory, 0.3))
    fields.update(weapon(robot, ctx, reach=7.0))
    return fields


def sentry(robot, ctx):
    obs, team = ctx.obs, ctx.team
    fields = {}
    if robot['weak'] or robot['hp'] < robot['max_hp'] * 0.38:
        goal = ctx.zone(team, 'supply')
    elif not ctx.controls(f'{team}_outpost'):
        goal = ctx.zone(team, 'central')
    else:
        # Disciplined crossfire patrol near own central highland without crossing midline
        lateral = 0.9 * math.sin(ctx.time * 0.18)
        cx, cy = ctx.zone('red', 'central')
        goal = _own_world(team, max(5.2, cx - 0.8), min(max(cy + lateral, 3.0), 12.0))
    moving = distance(robot, goal) > 0.5
    fields.update(drive(robot, goal, obs, ctx.memory, 0.28))
    shot = weapon(robot, ctx, reach=7.0)
    fields.update(shot)
    _posture_update(robot, ctx, fields, shot, moving, goal, prefer_defense=True)
    fields.update(ammo_fields(robot, ctx, 50, 100, 100, 50))
    return fields


ROLES['infantry'] = infantry
ROLES['sentry'] = sentry
'''


def _wolfpack_override() -> str:
    return _common_helpers() + '''
# Archetype 2: Wolfpack Anti-Sentry Focus & Kite (多车扇形包抄卡距猎杀哨兵型)
# Coordinates slots 3, 4, 7 to surround the enemy sentry at 5.7-6.5m and disengage when hot/low.

def _kite_ring_goal(robot, target_xy, team, slot_angle_offset, standoff=6.0):
    tx, ty = target_xy
    home_x, home_y = _own_world(team, 6.0, 7.5)
    base_ang = math.atan2(home_y - ty, home_x - tx) + slot_angle_offset
    gx = min(max(tx + standoff * math.cos(base_ang), 1.4), 26.6)
    gy = min(max(ty + standoff * math.sin(base_ang), 1.4), 13.6)
    return (gx, gy)


def infantry(robot, ctx):
    obs, team, enemy = ctx.obs, ctx.team, ctx.enemy
    fields = {}
    if obs['tick'] == 0:
        fields['profile'] = {'chassis': robot['chassis_profile'], 'weapon': robot['weapon_profile']}
    fields.update(ammo_fields(robot, ctx, 35, 150, 100, 150))
    hot = robot.get('heat', 0) > robot.get('max_heat', 200) * 0.78
    if robot['weak'] or robot['hp'] < robot['max_hp'] * 0.42:
        fields.update(drive(robot, ctx.zone(team, 'supply'), obs, ctx.memory))
        fields.update(weapon(robot, ctx, reach=6.8, structures=False))
        return fields
    if ctx.time < 1.2:
        return fields

    prey = _find_hostile_sentry(ctx)
    angle_off = 0.92 if int(robot['slot']) % 2 == 1 else -0.92
    if prey is not None:
        standoff = 8.0 if hot else (5.9 + 0.35 * math.sin(ctx.time * 0.6 + int(robot['slot'])))
        goal = _kite_ring_goal(robot, (prey['x'], prey['y']), team, angle_off, standoff=standoff)
    else:
        # Enemy sentry dead or hidden: pressure enemy central / outpost immediately
        goal = outpost_card_spot(ctx, enemy, 1 if int(robot['slot']) % 2 else -1)

    fields.update(drive(robot, goal, obs, ctx.memory, 0.28))
    fields.update(weapon(robot, ctx, reach=7.0))
    return fields


def sentry(robot, ctx):
    obs, team, enemy = ctx.obs, ctx.team, ctx.enemy
    fields = {}
    prey = _find_hostile_sentry(ctx)
    if robot['weak'] or robot['hp'] < robot['max_hp'] * 0.32:
        goal = ctx.zone(team, 'supply')
    elif not ctx.controls(f'{team}_outpost') and (prey is None or distance(robot, ctx.zone(team, 'central')) < 6.0):
        goal = ctx.zone(team, 'central')
    elif prey is not None:
        goal = _kite_ring_goal(robot, (prey['x'], prey['y']), team, 0.0, standoff=6.2)
    else:
        goal = ctx.zone(enemy, 'central')
    moving = distance(robot, goal) > 0.5
    fields.update(drive(robot, goal, obs, ctx.memory, 0.28))
    shot = weapon(robot, ctx, reach=7.0)
    fields.update(shot)
    _posture_update(robot, ctx, fields, shot, moving, goal, prefer_defense=False)
    fields.update(ammo_fields(robot, ctx, 40, 100, 100, 50))
    return fields


ROLES['infantry'] = infantry
ROLES['sentry'] = sentry
'''


def _split_feint_override() -> str:
    return _common_helpers() + '''
# Archetype 3: Split-Push & Feint Outpost Raid (正面卡射程外佯攻 + 侧翼偷前哨拉扯型)
# One lane baits the enemy sentry at 7.6-8.3m (just outside 7m weapon range), while the flanker
# raids the enemy outpost/central zone and kites back whenever the sentry rotates to defend.

def infantry(robot, ctx):
    obs, team, enemy = ctx.obs, ctx.team, ctx.enemy
    fields = {}
    if obs['tick'] == 0:
        fields['profile'] = {'chassis': robot['chassis_profile'], 'weapon': robot['weapon_profile']}
    fields.update(ammo_fields(robot, ctx, 35, 150, 100, 160))
    if robot['weak'] or robot['hp'] < robot['max_hp'] * 0.36:
        fields.update(drive(robot, ctx.zone(team, 'supply'), obs, ctx.memory))
        fields.update(weapon(robot, ctx, reach=6.8, structures=False))
        return fields
    if ctx.time < 1.2:
        return fields

    foe_sentry = _find_hostile_sentry(ctx)
    mates = sorted(r['slot'] for r in obs['robots'] if r['role'] == 'infantry')
    is_raider = (mates and robot['slot'] == mates[0])

    if is_raider:
        raid_spot = ctx.zone(enemy, 'central')
        if foe_sentry is not None and math.hypot(foe_sentry['x'] - raid_spot[0], foe_sentry['y'] - raid_spot[1]) < 4.6:
            # Sentry came back to defend: pull back along flank to waste its rotation without dying
            goal = _own_world(team, 15.2, 12.6 if team == 'red' else 2.4)
        else:
            goal = raid_spot if ctx.controls(f'{enemy}_outpost', enemy) else outpost_card_spot(ctx, enemy, 1)
    else:
        # Decoy unit: dance at 7.7m from enemy sentry on opposite flank to hold its attention
        if foe_sentry is not None:
            ang = math.atan2(7.5 - foe_sentry['y'], 14.0 - foe_sentry['x']) + 0.65 * math.sin(ctx.time * 0.45)
            gx = min(max(foe_sentry['x'] + 7.7 * math.cos(ang), 1.5), 26.5)
            gy = min(max(foe_sentry['y'] + 7.7 * math.sin(ang), 1.5), 13.5)
            goal = (gx, gy)
        else:
            goal = outpost_card_spot(ctx, enemy, -1)

    fields.update(drive(robot, goal, obs, ctx.memory, 0.28))
    fields.update(weapon(robot, ctx, reach=7.0))
    return fields


ROLES['infantry'] = infantry
'''


def _shadow_human_override(shadow_json_path: Path) -> str:
    escaped = str(shadow_json_path.resolve()).replace("\\", "\\\\")
    return _common_helpers() + f'''
# Archetype 4: RMUC 2026 Regional Tournament Real Human Team Shadow Opponent
import json as _json
_SHADOW_DATA = _json.loads(open({escaped!r}, 'r', encoding='utf-8').read())['frames']


def _shadow_goal(slot_str, ctx):
    seq = _SHADOW_DATA.get(slot_str)
    if not seq:
        return ctx.zone(ctx.team, 'central')
    idx = min(max(int(ctx.time), 0), len(seq) - 1)
    cx, cy = seq[idx]
    return _own_world(ctx.team, cx, cy)


def infantry(robot, ctx):
    obs, team = ctx.obs, ctx.team
    fields = {{}}
    if obs['tick'] == 0:
        fields['profile'] = {{'chassis': robot['chassis_profile'], 'weapon': robot['weapon_profile']}}
    fields.update(ammo_fields(robot, ctx, 30, 150, 100, 160))
    if robot['weak'] or robot['hp'] < robot['max_hp'] * 0.28:
        fields.update(drive(robot, ctx.zone(team, 'supply'), obs, ctx.memory))
        fields.update(weapon(robot, ctx, reach=6.8, structures=False))
        return fields
    if ctx.time < 1.2:
        return fields
    goal = _shadow_goal(str(robot['slot']), ctx)
    fields.update(drive(robot, goal, obs, ctx.memory, 0.3))
    fields.update(weapon(robot, ctx, reach=7.0))
    return fields


def sentry(robot, ctx):
    obs, team = ctx.obs, ctx.team
    fields = {{}}
    if robot['weak'] or robot['hp'] < robot['max_hp'] * 0.26:
        goal = ctx.zone(team, 'supply')
    elif not ctx.controls(f'{{team}}_outpost') and int(ctx.time) % 35 < 12:
        goal = ctx.zone(team, 'central')
    else:
        goal = _shadow_goal('7', ctx)
    moving = distance(robot, goal) > 0.5
    fields.update(drive(robot, goal, obs, ctx.memory, 0.3))
    shot = weapon(robot, ctx, reach=7.0)
    fields.update(shot)
    _posture_update(robot, ctx, fields, shot, moving, goal, prefer_defense=False)
    fields.update(ammo_fields(robot, ctx, 40, 100, 100, 50))
    return fields


ROLES['infantry'] = infantry
ROLES['sentry'] = sentry
'''


def _weak_ally_override() -> str:
    return _common_helpers() + '''
# Sim2Real Adversity Teammate: Conservative/hesitant teammates that retreat early (HP < 55%)
# and stay near rear defensive zones, testing whether our sentry can carry under adversity.

def infantry(robot, ctx):
    obs, team = ctx.obs, ctx.team
    fields = {}
    if obs['tick'] == 0:
        fields['profile'] = {'chassis': robot['chassis_profile'], 'weapon': robot['weapon_profile']}
    fields.update(ammo_fields(robot, ctx, 50, 120, 80, 260))
    if robot['weak'] or robot['hp'] < robot['max_hp'] * 0.58:
        fields.update(drive(robot, ctx.zone(team, 'supply'), obs, ctx.memory))
        fields.update(weapon(robot, ctx, reach=6.0, structures=False))
        return fields
    if ctx.time < 2.5:
        return fields
    # Hesitant rear-guard positioning (canonical x ~ 4.8..6.8)
    upper = (int(robot['slot']) % 2 == 1)
    goal = _own_world(team, 5.6, 10.2 if upper else 4.8)
    fields.update(drive(robot, goal, obs, ctx.memory, 0.35))
    fields.update(weapon(robot, ctx, reach=6.5, structures=False))
    return fields


ROLES['infantry'] = infantry
'''


def generate_strategies(baseline_path: Path, out_dir: Path, shadow_json_path: Path) -> dict[str, Path]:
    """Materialize all custom opponent and teammate strategy files into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_code = baseline_path.read_text(encoding="utf-8")
    specs = {
        "turtle_lead_control": _turtle_override(),
        "wolfpack_anti_sentry": _wolfpack_override(),
        "split_feint_outpost": _split_feint_override(),
        "shadow_human_2026": _shadow_human_override(shadow_json_path),
        "weak_passive_ally": _weak_ally_override(),
    }
    paths: dict[str, Path] = {}
    for name, suffix in specs.items():
        target = out_dir / f"{name}.py"
        target.write_text(base_code + "\n" + suffix, encoding="utf-8")
        paths[name] = target
    return paths
