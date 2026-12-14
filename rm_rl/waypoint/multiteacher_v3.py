"""Experimental task gate and explicit teacher arbitration, protocol inputs only.

No task decision reads Arena snapshots. Teacher suggestions may use their native
Arena observations; their information advantage remains a recorded limitation.
"""
import math
import numpy as np
from . import protocol27 as protocol
from .radar import canonical_xy

SCHEMA='radar27-multiteacher-v3'
MODES=('defend','recover','advance')
FEATURE_DIM=protocol.FEATURE_DIM+3
ANCHORS=np.asarray([(10.8,7.5),(11.13,10.64),(11.71,12.08),(1.4,13.),(17.2,7.5)],dtype=np.float32)
ACTION_SPEC=dict(schema='radar-waypoints-v1',names=['own_central','point_a','point_b','supply','enemy_central'],
                 anchors=ANCHORS.tolist(),supply_index=3,max_assignment_error_m=.05)
# Recovery can finish at central when teachers no longer recommend supply.
ALLOWED={'defend':(0,1,2,3),'recover':(0,3),'advance':(0,1,2,3,4)}
GATE_CONFIG=dict(recover_enter_hp=.25,recover_exit_hp=.60,advance_hp=.65,
                 advance_ammo=60,advance_exit_ammo=20,advance_exit_hp=.50,stable_control_s=10.,advance_min_mode_hold_s=5.,threat_radius_m=4.,allow_temporary_control=1.,control_unknown_grace_s=.5)

def contract():
    return dict(schema=SCHEMA,base_contract=protocol.contract(),
                feature_names=(*protocol.FEATURE_NAMES,*(f'task.{m}' for m in MODES)),
                task_gate=GATE_CONFIG,allowed_actions=ALLOWED,action_contract=ACTION_SPEC,
                assumptions=['Task one-hot is locally derived state, not extra sensor telemetry.',
                             'Task arbitration is a hand-authored heuristic, not an optimal-action oracle.',
                             'V3 accepts own temporary control only with explicit no-enemy-control evidence; known loss/conflict immediately vetoes.',
                             'Unknown control cannot admit advance; already advancing may bridge at most 0.5 seconds since last confirmed control.',
                             'Temporary control is not proof of teammate coverage; existing enemy threat checks remain mandatory.',
                             'All teachers observe the same live trajectory with separate continuous memories.',
                             'Unsupported teacher coordinates are rejected and logged, never silently snapped.'])

def mode_from_features(f):
    if len(f)!=FEATURE_DIM:raise ValueError('multiteacher feature dimension mismatch')
    task=np.asarray(f[-3:])
    if not np.isin(task,[0,1]).all() or task.sum()!=1:raise ValueError('invalid task one-hot')
    return MODES[int(task.argmax())]

def action_id(goal):
    if goal is None:return None
    g=np.asarray(goal,dtype=float)
    if g.shape!=(2,) or not np.isfinite(g).all():return None
    d=np.linalg.norm(ANCHORS-g,axis=1);i=int(d.argmin())
    return i if d[i]<=ACTION_SPEC['max_assignment_error_m'] else None

def allowed_goal(goal,features):
    return action_id(goal) in ALLOWED[mode_from_features(features)]

def mask_logits(logits,features,anchors):
    if np.asarray(anchors).shape!=ANCHORS.shape or not np.allclose(anchors,ANCHORS,atol=1e-6):raise ValueError('wrong multi-teacher action vocabulary')
    out=np.full_like(logits,-np.inf)
    ids=list(ALLOWED[mode_from_features(features)]);out[ids]=logits[ids]
    return out

class TaskGate:
    def __init__(self,config=None):
        self.config={**GATE_CONFIG,**(config or {})}
        if any(not math.isfinite(v) or v<0 for v in self.config.values()):raise ValueError('invalid gate thresholds')
        if self.config['advance_exit_ammo']>self.config['advance_ammo'] or self.config['advance_exit_hp']>self.config['advance_hp']:raise ValueError('exit threshold exceeds entry threshold')
        self.mode='defend';self.changed_at=0.;self.stable_since=None;self.last=-math.inf
        self.reason='initial';self.threat=None
        self.last_control_ok=None;self.control_evidence={};self.control_state='unknown'

    def update(self,f,now):
        if not math.isfinite(now) or now<self.last:raise ValueError('task time moved backwards')
        previous_time=self.last if math.isfinite(self.last) else now
        self.last=now
        get=lambda name:protocol.value(f,name)
        hp,maxhp,ammo=(get('ally.7.'+n) for n in ('hp','max_hp','allowance'))
        ratio=hp/maxhp if hp is not None and maxhp is not None and maxhp>0 else None
        located=all(get('ally.7.'+n) is not None for n in ('x','y'))
        # Read the two independent protocol perspectives; never infer enemy
        # ownership from absence of own full control.
        states=[];self.control_evidence={}
        for site in ('outpost','base'):
            evidence={f'{team}_{state}':get(f'ally.{site}.{team}_control_{state}')
                      for team in ('ally','enemy') for state in ('full','temporary','none')}
            self.control_evidence[site]=evidence
            if evidence['enemy_full']==1 or evidence['enemy_temporary']==1:
                state='enemy_control_or_conflict'
            elif evidence['ally_none']==1:
                state='own_control_lost'
            elif evidence['ally_temporary']==1 and not self.config['allow_temporary_control']:
                state='temporary_control_disabled'
            elif ((evidence['ally_full']==1 or evidence['ally_temporary']==1)
                  and evidence['enemy_full']==0 and evidence['enemy_temporary']==0
                  and evidence['enemy_none']==1):
                state='temporary' if evidence['ally_temporary']==1 else 'full'
            else:state='unknown'
            states.append(state)
        veto=next((s for s in states if s not in ('full','temporary','unknown')),None)
        confirmed=veto is None and 'unknown' not in states
        within_grace=(self.last_control_ok is not None and
                      now-self.last_control_ok<=self.config['control_unknown_grace_s']+1e-9)
        if confirmed:
            # A late update cannot retroactively bridge a longer unknown gap.
            if self.control_state=='unknown':
                if not within_grace:self.stable_since=None
                elif self.stable_since is not None:self.stable_since+=max(0.,now-previous_time)
            self.last_control_ok=now
            if self.stable_since is None:self.stable_since=now
            self.control_state='temporary' if 'temporary' in states else 'full'
        elif veto:
            self.control_state=veto;self.stable_since=None;self.last_control_ok=None
        else:
            self.control_state='unknown'
            if not within_grace:self.stable_since=None
        # Keep a short discontinuity from restarting the entire stability wait,
        # but exclude all unknown time from that wait.
        if not confirmed and not veto and self.stable_since is not None:
            self.stable_since+=max(0.,now-previous_time)
        safe=confirmed or (veto is None and within_grace and self.mode=='advance')
        known=True;threat=False
        for slot in (1,3,4,7):
            alive=get(f'enemy.{slot}.alive')
            if alive==0:continue
            x,y=get(f'enemy.{slot}.x'),get(f'enemy.{slot}.y')
            if alive is None or x is None or y is None:known=False;continue
            threat |= any(math.hypot(x-a,y-b)<self.config['threat_radius_m'] for a,b in ANCHORS[:3])
        self.threat=threat if known else None
        if not located or ratio is None or get('ally.7.alive')!=1:
            target,reason='defend','missing_or_dead_self'
        elif ratio<self.config['recover_enter_hp'] or (self.mode=='recover' and ratio<self.config['recover_exit_hp']):
            target,reason='recover','low_hp_or_recovery_hold'
        elif not safe:
            target,reason='defend','control_'+self.control_state
        elif not known or threat:
            target,reason='defend','enemy_threat_or_missing_enemy_information'
        elif self.mode=='advance' and ratio>=self.config['advance_exit_hp'] and ammo is not None and ammo>=self.config['advance_exit_ammo']:
            target,reason='advance',('control_unknown_grace' if not confirmed else 'advance_resource_hysteresis')
        elif confirmed and self.stable_since is not None and now-self.stable_since>=self.config['stable_control_s'] and ratio>=self.config['advance_hp'] and ammo is not None and ammo>=self.config['advance_ammo']:
            target,reason='advance','stable_control_healthy_and_clear'
        else:target,reason='defend','advance_requirements_not_met'
        # Do not delay urgent defense/recovery. Only admission to advance is held.
        if target=='advance' and self.mode!=target and now-self.changed_at<self.config['advance_min_mode_hold_s']:
            target,reason=self.mode,'advance_admission_hold'
        if target!=self.mode:self.changed_at=now
        self.mode,self.reason=target,reason
        onehot=np.asarray([float(target==m) for m in MODES],dtype=np.float32)
        return np.concatenate((f,onehot))

class MultiAdapter:
    def __init__(self,config,team,seed):
        from .protocol27_sim import ProtocolAdapter
        self.base=ProtocolAdapter(config,team,seed);self.gate=TaskGate()
    @property
    def sent(self):return self.base.sent
    @property
    def dropped(self):return self.base.dropped
    def observe(self,frame):return self.gate.update(self.base.observe(frame),float(frame['time']))

def select_teacher(features,suggestions):
    """suggestions: teacher name -> canonical goal. Return auditable selection."""
    mode=mode_from_features(features)
    ids={name:action_id(goal) for name,goal in suggestions.items()}
    permitted={n:i for n,i in ids.items() if i in ALLOWED[mode]}
    if mode=='recover':
        order=['balanced','conservative','assault']
        # Prefer an actual supply recommendation, not a fabricated label.
        name=next((n for n in order if permitted.get(n)==3),None)
        reason='teacher_supply_recommendation'
    elif mode=='advance':
        order=['assault','balanced','conservative'];name=next((n for n in order if n in permitted),None)
        reason='advance_teacher_priority'
    else:
        # Conservative teacher also uses a home outpost point to hold while
        # replenishing ammunition remotely; never invent that target ourselves.
        contested=protocol.value(features,'ally.outpost.ally_control_full')!=1
        ammo=protocol.value(features,'ally.7.allowance')
        low_ammo=ammo is not None and ammo<30
        order=['conservative','balanced','assault'] if contested or low_ammo else ['balanced','conservative','assault']
        name=next((n for n in order if n in permitted),None)
        reason='contested_home_priority' if contested else 'low_ammo_home_priority' if low_ammo else 'balanced_defense_priority'
    if name is None:
        name=next((n for n in ('balanced','conservative','assault') if n in permitted),None)
        reason='permitted_teacher_fallback' if name else 'no_permitted_teacher_target'
    return dict(task=mode,teacher=name,action=permitted.get(name),reason=reason,
                suggestions={n:None if g is None else list(map(float,g)) for n,g in suggestions.items()},
                suggestion_actions=ids,rejected_teachers=[n for n in ids if n not in permitted])
