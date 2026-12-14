# Standard-library-only target-head runtime, embedded by export_arena_policy.py.
import base64 as _b64
import json as _json
import struct as _struct
import zlib as _zlib

_RL = _json.loads(_zlib.decompress(_b64.b85decode(_RL_PAYLOAD)))
_RL_MEAN, _RL_STD = _RL['mean'], _RL['std']
_RL_TENSORS = {}
for _name, (_shape, _encoded) in _RL['tensors'].items():
    _raw = _b64.b85decode(_encoded)
    _values = _struct.unpack('<' + 'e' * (len(_raw) // 2), _raw)
    _RL_TENSORS[_name] = ([_values[i:i + _shape[1]] for i in range(0, len(_values), _shape[1])]
                          if len(_shape) == 2 else _values)
del _raw, _values, _encoded
_RL_SLOTS = (1, 2, 3, 4, 6, 7)
_RL_MAXHP = (450., 250., 400., 400., 100., 400.)
RL_MODE = 'model'  # 'baseline' gives an otherwise identical rule-policy control.


def _rl_linear(x, prefix):
    weights, bias = _RL_TENSORS[prefix + '.weight'], _RL_TENSORS[prefix + '.bias']
    return [sum(a * b for a, b in zip(row, x)) + c for row, c in zip(weights, bias)]


def _rl_norm_relu(x, prefix):
    mu = sum(x) / len(x)
    inv = 1. / math.sqrt(sum((a - mu) ** 2 for a in x) / len(x) + 1e-5)
    return [max(0., (a - mu) * inv * w + b) for a, w, b in
            zip(x, _RL_TENSORS[prefix + '.weight'], _RL_TENSORS[prefix + '.bias'])]


def rl_target_probs(raw_obs):
    if len(raw_obs) != 161 or not all(math.isfinite(v) for v in raw_obs):
        raise ValueError('invalid 161-D model observation')
    x = [(v - m) / s for v, m, s in zip(raw_obs, _RL_MEAN, _RL_STD)]
    x = _rl_norm_relu(_rl_linear(x, 'trunk.0.0'), 'trunk.0.1')
    x = _rl_norm_relu(_rl_linear(x, 'trunk.0.3'), 'trunk.1')
    logits = _rl_linear(x, 'head_target')
    logits[4] = -1e9
    top = max(logits)
    p = [math.exp(v - top) for v in logits]
    total = sum(p)
    return [v / total for v in p]


def _rl_slot(r):
    value = r.get('slot', r.get('id', -1))
    try:
        return int(str(value).split('-')[-1])
    except (ValueError, TypeError):
        return -1


def _rl_public_robots(tree, team=None):
    # Accept either a flat list, id-keyed records, or red/blue grouped records.
    if isinstance(tree, list):
        for r in tree:
            yield from _rl_public_robots(r, team)
    elif isinstance(tree, dict):
        if 'hp' in tree and ('slot' in tree or 'id' in tree):
            r = dict(tree)
            r.setdefault('team', team or str(r.get('id', '')).split('-')[0])
            yield r
        else:
            for key, value in tree.items():
                if isinstance(value, dict) and 'hp' in value:
                    value = dict(value)
                    value.setdefault('id', str(key))
                yield from _rl_public_robots(value, key if key in ('red', 'blue') else team)


def _rl_frac(a, b):
    return max(0., min(1.5, a / (b if abs(b) >= 1e-6 else 1.)))


def rl_observation(robot, obs, memory):
    """Training feature order; inaccessible quantities stay at training means."""
    v = list(_RL_MEAN)
    blue = obs['team'] == 'blue'
    sign = -1. if blue else 1.
    ex, ey = float(robot['x']), float(robot['y'])
    x, y = (28. - ex, 15. - ey) if blue else (ex, ey)
    yaw = float(robot['aim']) + (math.pi if blue else 0.)
    hp, mh = float(robot['hp']), float(robot['max_hp'])
    heat, limit = float(robot['heat']), float(robot['max_heat'])
    v[:8] = [x / 14. - 1., y / 7.5 - 1., float(robot.get('z', 0.)) / 6.,
             _rl_frac(hp, mh), float(robot['alive']), float(robot.get('vulnerability', 0.)),
             _rl_frac(heat, limit), _rl_frac(limit - heat, limit)]
    # power_limit is a budget, not the measured power draw used in training.
    v[9:15] = [math.sin(yaw), math.cos(yaw), memory.get('shots', 0.) / 400.,
                _rl_frac(mh, 400.), limit / 260., 0.]
    t = max(0., float(obs['time']))
    v[15:17] = [t / 450., max(0., min(1., 1. - t / 450.))]
    own = {_rl_slot(r): r for r in obs['robots']}
    seen = {_rl_slot(r): r for r in obs.get('enemies', [])}
    public = {_rl_slot(r): r for r in _rl_public_robots(obs.get('referee', {}).get('robots', []))
              if r.get('team') in ('red', 'blue') and r['team'] != obs['team']}
    for enemy in (False, True):
        for j, slot in enumerate(_RL_SLOTS):
            start = (71 + 12 * j) if enemy else (17 + 9 * j)
            absent = (obs.get('season', '2027') == '2027' and slot in (2, 6))
            if absent:
                width = 12 if enemy else 9
                v[start:start + width] = [0.] * width
                if enemy:
                    v[start + 2] = 1.
                continue
            r = dict(public.get(slot, {})) if enemy else dict(own.get(slot, {}))
            if enemy:
                # Public HP may be used; only the visual record supplies position.
                r.update(seen.get(slot, {}))
            known = slot in seen if enemy else slot in own
            live = bool(r.get('alive', r.get('hp', 0) > 0)) if r else False
            visible = known and live and 'x' in r and 'y' in r
            if visible:
                dx, dy = (float(r['x']) - ex) * sign, (float(r['y']) - ey) * sign
                v[start:start + 3] = [dx / 28., dy / 15., math.hypot(dx, dy) / math.hypot(28., 15.)]
            else:
                v[start:start + 3] = [0., 0., 1. if enemy else 0.]
            if r:
                if 'hp' in r and 'max_hp' in r:
                    v[start + 3] = _rl_frac(float(r['hp']), float(r['max_hp']))
                v[start + 4] = float(live)
            elif not enemy:
                v[start:start + 9] = [0.] * 9
            cap = start + (7 if enemy else 5)
            if enemy:
                if 'vulnerability' in r:
                    v[start + 5] = float(r['vulnerability'])
                v[start + 6] = float(visible)
                if not visible:
                    v[start + 11] = 0.
            if 'max_hp' in r:
                v[cap] = _rl_frac(float(r['max_hp']), _RL_MAXHP[j])
            if 'max_heat' in r:
                heavy = slot == 1
                v[cap + 1] = 0. if heavy else float(r['max_heat']) / 260.
                v[cap + 2] = float(r['max_heat']) / 240. if heavy else 0.
    for side_index, side in enumerate((obs['team'], 'red' if blue else 'blue')):
        for k, collection in enumerate(('bases', 'outposts')):
            b = obs.get(collection, {}).get(side, {})
            offset = 143 + side_index * 4 + k * 2
            if 'hp' in b and 'max_hp' in b:
                v[offset:offset + 2] = [_rl_frac(float(b['hp']), float(b['max_hp'])), float(b['hp'] > 0)]
    economy = obs.get('teams', {}).get(obs['team'], {})
    if 'resources' in economy:
        v[151] = float(economy['resources']) / 4000.
    return v


_rl_rule_enemy_target = enemy_target


def enemy_target(robot, ctx, reach):
    if robot.get('role') != 'sentry' or RL_MODE == 'baseline':
        return _rl_rule_enemy_target(robot, ctx, reach)
    mem = ctx.state.setdefault('rl_target', {})
    try:
        now = float(ctx.time)
        if now >= mem.get('next_inference', -1.) or 'probs' not in mem:
            mem['probs'] = rl_target_probs(rl_observation(robot, ctx.obs, mem))
            mem['next_inference'] = now + 1.
            mem['inferences'] = mem.get('inferences', 0) + 1
        candidates = []
        for e in ctx.obs.get('enemies', []):
            slot = _rl_slot(e)
            if slot not in _RL_SLOTS or slot == 6:
                continue
            if (not e.get('alive') or not e.get('targetable', True) or e.get('invulnerable')
                    or distance(robot, (e['x'], e['y'])) > reach or not ballistic_reachable(robot, e)):
                continue
            candidates.append((mem['probs'][_RL_SLOTS.index(slot)], -slot, e))
        best = max(candidates, key=lambda row: row[:2]) if candidates else None
        if best is None or best[0] <= mem['probs'][6]:
            mem['selected_slot'] = None
            return None  # The unchanged weapon() can still consider structures/drones.
        mem['selected_slot'] = _rl_slot(best[2])
        return intercept(robot, best[2])
    except Exception as exc:
        mem['errors'] = mem.get('errors', 0) + 1
        mem['last_error'] = str(exc)[:160]
        return _rl_rule_enemy_target(robot, ctx, reach)


_rl_base_act = act


def act(observation, state):
    state = dict(state or {})
    mem = state.setdefault('rl_target', {})
    now = float(observation['time'])
    if now < mem.get('last_time', -1.):
        mem.clear()
    for r in observation['robots']:
        if str(r['slot']) in observation['controlled_ids'] and r.get('role') == 'sentry':
            ammo = float(r.get('ammo', 0))
            # Ammo is remaining stock. Reconstruct spent rounds, never use stock as cumulative shots.
            if r.get('alive') and mem.get('was_alive', False) and 'ammo' in mem:
                mem['shots'] = mem.get('shots', 0.) + max(0., mem['ammo'] - ammo)
            mem.update(ammo=ammo, was_alive=bool(r.get('alive')))
            break
    mem['last_time'] = now
    return _rl_base_act(observation, state)
