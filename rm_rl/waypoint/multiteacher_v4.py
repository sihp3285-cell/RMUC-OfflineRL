"""Opus assault/guard plus frozen balanced baseline, three-point student.

Reuse the frozen V3 protocol-only task gate, including its original defensive
threat region. Three output points do not redefine that region.
"""
import numpy as np
from . import multiteacher_v3 as v3, protocol27 as protocol

SCHEMA='radar27-multiteacher-opus-v4'
MODES=v3.MODES
FEATURE_DIM=v3.FEATURE_DIM
GATE_CONFIG=dict(v3.GATE_CONFIG)
TaskGate=v3.TaskGate
MultiAdapter=v3.MultiAdapter
mode_from_features=v3.mode_from_features
ANCHORS=np.asarray([(10.8,7.5),(1.4,13.),(17.2,7.5)],dtype=np.float32)
ACTION_SPEC=dict(schema='radar-waypoints-v1',names=['own_central','supply','enemy_central'],
                 anchors=ANCHORS.tolist(),supply_index=1,max_assignment_error_m=.05)
ALLOWED={'defend':(0,1),'recover':(0,1),'advance':(0,1,2)}


def contract():
    return dict(schema=SCHEMA,base_contract=protocol.contract(),feature_names=(*protocol.FEATURE_NAMES,*(f'task.{m}' for m in MODES)),
        task_gate=GATE_CONFIG,gate_implementation=v3.SCHEMA,threat_anchors=v3.ANCHORS[:3].tolist(),
        allowed_actions=ALLOWED,action_contract=ACTION_SPEC,
        assumptions=['Protocol-only V3 gate retained unchanged; no truth in student features.',
                     'Three teacher sources may give identical targets; source diversity is not behavioral diversity.',
                     'No targets A/B: none of the chosen teachers supplies these labels.',
                     'Student deployment includes 1 s confirmation and 2 s minimum hold; no no-hysteresis student variant.',
                     'Teacher observations include native Arena information unavailable to radar student.'])


def action_id(goal):
    if goal is None:return None
    g=np.asarray(goal,dtype=float)
    if g.shape!=(2,) or not np.isfinite(g).all():return None
    d=np.linalg.norm(ANCHORS-g,axis=1);i=int(d.argmin())
    return i if d[i]<=.05 else None


def allowed_goal(goal,features):return action_id(goal) in ALLOWED[mode_from_features(features)]


def mask_logits(logits,features,anchors):
    if np.asarray(anchors).shape!=ANCHORS.shape or not np.allclose(anchors,ANCHORS,atol=1e-6):raise ValueError('wrong V4 anchors')
    out=np.full_like(logits,-np.inf);ids=list(ALLOWED[mode_from_features(features)]);out[ids]=logits[ids];return out


def select_teacher(features,suggestions):
    mode=mode_from_features(features);ids={n:action_id(g) for n,g in suggestions.items()}
    permitted={n:i for n,i in ids.items() if i in ALLOWED[mode]}
    name=None
    if mode=='recover':
        order=['balanced','conservative','assault'];name=next((n for n in order if permitted.get(n)==1),None)
        reason='teacher_supply_recommendation'
    elif mode=='advance':
        order=['assault','balanced','conservative'];reason='advance_teacher_priority'
    else:
        contested=protocol.value(features,'ally.outpost.ally_control_full')!=1
        ammo=protocol.value(features,'ally.7.allowance');low=ammo is not None and ammo<30
        order=['conservative','balanced','assault'] if contested or low else ['balanced','conservative','assault']
        reason='contested_home_priority' if contested else 'low_ammo_home_priority' if low else 'balanced_defense_priority'
    if name is None:name=next((n for n in order if n in permitted),None)
    if name is None:reason='no_permitted_teacher_target'
    return dict(task=mode,teacher=name,action=permitted.get(name),reason=reason,
                suggestions={n:None if g is None else list(map(float,g)) for n,g in suggestions.items()},
                suggestion_actions=ids,rejected_teachers=[n for n in ids if n not in permitted])
