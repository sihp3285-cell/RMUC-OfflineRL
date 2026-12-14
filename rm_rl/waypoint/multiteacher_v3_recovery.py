"""V3 five-point teachers ported to the same delayed protocol cache as students.

No Arena observation, occupancy, weak/tipped flag or hidden teacher state enters
label selection. This is an explicit adaptation, not native-teacher equivalence.
"""
import math
import numpy as np
from . import protocol27 as protocol, multiteacher_v3 as v3

SCHEMA = 'radar27-multiteacher-v3-recovery-v2'
MODES = v3.MODES
ANCHORS = v3.ANCHORS.copy()
ACTION_SPEC = dict(v3.ACTION_SPEC)
ALLOWED = {**v3.ALLOWED, 'recover': (3,)}
GATE_CONFIG = dict(v3.GATE_CONFIG)
TaskGate = v3.TaskGate
FEATURE_DIM = protocol.FEATURE_DIM + 2 + 3
MEMORY_NAMES = ('memory.recovery', 'memory.resupply')
MEMORY_CONFIG = dict(recovery_enter_hp=.25, recovery_exit_hp=.60,
                     resupply_enter_ammo=30, resupply_exit_ammo=100,
                     resupply_after_elapsed_s=20)
action_id = v3.action_id


def as_v3(f):
    if len(f) != FEATURE_DIM or not np.isfinite(f).all():
        raise ValueError('invalid aligned feature vector')
    if not np.isin(f[318:320], [0, 1]).all():
        raise ValueError('invalid memory bits')
    return np.concatenate((f[:318], f[-3:]))


def mode_from_features(f):
    return v3.mode_from_features(as_v3(f))


def allowed_goal(goal, features):
    return action_id(goal) in ALLOWED[mode_from_features(features)]


def mask_logits(logits, features, anchors):
    if np.asarray(anchors).shape != ANCHORS.shape or not np.allclose(anchors, ANCHORS, atol=1e-6):
        raise ValueError('wrong recovery action vocabulary')
    out = np.full_like(logits, -np.inf)
    ids = list(ALLOWED[mode_from_features(features)])
    out[ids] = logits[ids]
    return out


def select_teacher(features, suggestions):
    selected = v3.select_teacher(as_v3(features), suggestions)
    if selected['action'] is not None and selected['action'] not in ALLOWED[mode_from_features(features)]:
        raise ValueError('teacher target violates recovery contract')
    return selected


def contract():
    return dict(schema=SCHEMA, base_contract=protocol.contract(),
                feature_names=(*protocol.FEATURE_NAMES, *MEMORY_NAMES,
                               *(f'task.{m}' for m in MODES)),
                task_gate=GATE_CONFIG, gate_implementation=v3.SCHEMA,
                memory_config=MEMORY_CONFIG, allowed_actions=ALLOWED,
                action_contract=ACTION_SPEC,
                assumptions=[
                    'Teachers and student read exactly the same delayed protocol vector.',
                    'Two explicit memory bits derive only from past/current received protocol values; present at collection and inference.',
                    'No added raw telemetry; own/ally weak, tipped, max HP and actual card activation remain unavailable.',
                    'Balanced/assault weak-trigger retreat removed, not replaced with fabricated weak=false telemetry.',
                    'Teammate support is a position+positive-HP proxy, not certified card activation or non-weak eligibility.',
                    'Conservative per-card owner branch replaced with explicit whole-outpost control evidence from both protocol perspectives.',
                    'Recovery is a hand-authored protection: HP below 25% enters, HP at least 60% exits; teachers recommend supply and student recovery mask admits only supply.',
                    'Recovery never requires own full control or teammate proximity; no claim of an optimal retreat or guaranteed survival.',
                    'Five anchors retained; A may be used for non-recovery resupply, but is not treated as a guaranteed healing location.',
                    'Fixed A/B targets are unchanged; B center may lie outside the new map card polygon.',
                    'Unknown control does not count as confirmed loss or confirmed cover.',
                    'Missing self telemetry produces no teacher label; Arena executor fallback remains a simulation limitation.',
                    'Native low-level executor/teammates/opponents can still use Arena observations; their state is never a teacher label input.'])


class InputState:
    """Deployable feature state: no simulator types or truth arguments."""
    def __init__(self):
        self.gate = TaskGate()
        self.recovery = self.resupply = False
        self.last = -math.inf

    def update(self, base, now):
        if len(base) != protocol.FEATURE_DIM or not np.isfinite(base).all():
            raise ValueError('invalid protocol features')
        if not math.isfinite(now) or now < self.last:
            raise ValueError('time moved backwards')
        self.last = now
        get = lambda n: protocol.value(base, n)
        alive = get('ally.7.alive')
        if alive == 0:
            self.recovery = self.resupply = False
        elif alive == 1:
            hp, mx, ammo = (get('ally.7.'+n) for n in ('hp', 'max_hp', 'allowance'))
            if hp is not None and mx is not None and mx > 0:
                if hp / mx < .25: self.recovery = True
                if hp / mx >= .60: self.recovery = False
            remaining = get('remaining_s')
            if ammo is not None:
                if ammo < 30 and remaining is not None and remaining < 400:
                    self.resupply = True
                if ammo >= 100: self.resupply = False
        gated = self.gate.update(base, now)
        return np.concatenate((base, np.asarray([self.recovery, self.resupply], dtype=np.float32), gated[-3:]))


class MultiAdapter:
    def __init__(self, config, team, seed):
        from .protocol27_sim import ProtocolAdapter
        self.base = ProtocolAdapter(config, team, seed)
        self.state = InputState()
        self.gate = self.state.gate

    @property
    def sent(self): return self.base.sent

    @property
    def dropped(self): return self.base.dropped

    def observe(self, frame):
        return self.state.update(self.base.observe(frame), float(frame['time']))


def teacher_suggestions(features):
    """Pure label function; all memory is already explicit in features."""
    mode_from_features(features)  # validate complete input before interpreting bits
    get = lambda n: protocol.value(features, n)
    hp, mx, ammo, x, y = (get('ally.7.'+n) for n in ('hp', 'max_hp', 'allowance', 'x', 'y'))
    if (get('ally.7.alive') != 1 or any(v is None for v in (hp, mx, ammo, x, y)) or mx <= 0):
        return {n: None for n in ('balanced', 'conservative', 'assault')}

    def controls(site, view='ally', full=False):
        other = 'enemy' if view == 'ally' else 'ally'
        prefix = site + '.outpost.'
        return (get(prefix+view+'_control_full') == 1 or
                (not full and get(prefix+view+'_control_temporary') == 1)) and get(prefix+other+'_control_none') == 1

    def support(anchors):
        for slot in (1, 3, 4):
            ax, ay, ahp = (get(f'ally.{slot}.'+n) for n in ('x', 'y', 'hp'))
            if ahp is not None and ahp > 0 and ax is not None and ay is not None:
                if any(math.hypot(ax-p[0], ay-p[1]) < .6 for p in anchors): return True
        return False

    own_full = controls('ally', full=True)
    retreat = hp / mx < .25 and (support(ANCHORS[:1]) or own_full)
    balanced = 3 if retreat else 0
    assault = 3 if retreat else 4 if controls('enemy') else 0
    recovery, resupply = features[318:320].astype(bool)
    if recovery or mode_from_features(features) == 'recover':
        return {name: tuple(map(float, ANCHORS[3]))
                for name in ('balanced', 'conservative', 'assault')}
    if resupply and own_full:
        conservative = 1
    elif resupply and ammo == 0 and support(ANCHORS[:3]):
        conservative = 3
    else:
        # This is whole-position evidence, explicitly NOT a claim about which
        # central card is occupied. Unknown alone cannot trigger this branch.
        known_lost = (get('ally.outpost.ally_control_none') == 1 or
                      get('ally.outpost.enemy_control_full') == 1 or
                      get('ally.outpost.enemy_control_temporary') == 1)
        conservative = 2 if known_lost and controls('enemy', view='enemy', full=True) else 0
    return {n: tuple(map(float, ANCHORS[i])) for n, i in
            [('balanced', balanced), ('conservative', conservative), ('assault', assault)]}
