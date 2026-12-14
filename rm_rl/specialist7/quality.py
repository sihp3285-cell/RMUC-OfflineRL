"""Post-evaluation vetoes: real recovery and worst opponent groups matter."""
from collections import defaultdict
import json
from pathlib import Path
import numpy as np


def normal_recovery(events):
    pending=False;needs=successes=0
    for event in events:
        if not event['alive']:pending=False
        elif event['weak'] and event['hp']<100:
            if not pending:needs+=1;pending=True
        elif not event['weak'] and pending:successes+=1;pending=False
    return needs,successes


def composition_quality(candidate_rows,baseline_rows):
    reasons=[];needs=healed=normal_needs=normal_restored=0
    for row in candidate_rows:
        m=row['metrics'];hp=[e for e in m['recovery_events'] if e['hp']]
        needs+=len(hp);healed+=sum(e['recovered'] is not None for e in hp)
        n,s=normal_recovery(m['life_weak_events']);normal_needs+=n;normal_restored+=s
    if needs and not healed:reasons.append('HP recovery needs occurred but none actually recovered')
    if normal_needs and not normal_restored:reasons.append('Normal weak respawns occurred but none regained firing eligibility')
    groups={}
    for opponent in sorted({r['job']['opponent'] for r in candidate_rows}):
        a=[r['metrics'] for r in candidate_rows if r['job']['opponent']==opponent]
        b=[r['metrics'] for r in baseline_rows if r['policy']=='chase' and r['job']['opponent']==opponent]
        if not a or not b:raise ValueError('Unpaired opponent subgroup')
        wins_a=sum(m['win'] for m in a);wins_b=sum(m['win'] for m in b)
        control=float(np.mean([m['enemy_control_fraction'] for m in a])-np.mean([m['enemy_control_fraction'] for m in b]))
        deaths=float(np.mean([m['deaths'] for m in a])-np.mean([m['deaths'] for m in b]))
        groups[opponent]=dict(candidate_wins=wins_a,baseline_wins=wins_b,enemy_control_delta=control,deaths_delta=deaths)
        if wins_b-wins_a>=2 or control>.15 or deaths>1.:
            reasons.append('Material opponent-group regression: '+opponent)
    return dict(passed=not reasons,reasons=reasons,hp_needs=needs,hp_restored=healed,
                normal_weak_needs=normal_needs,normal_weak_restored=normal_restored,opponent_groups=groups,
                rule='No zero-recovery composition with observed needs. Veto an opponent group losing >=2 wins, >15pp control or >1 mean death versus frozen chase.')


def check_folders(candidate,baseline):
    return composition_quality(json.loads((Path(candidate)/'results.json').read_text()),json.loads((Path(baseline)/'results.json').read_text()))
