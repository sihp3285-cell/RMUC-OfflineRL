"""Read-only archive scoring and passive outpost fixtures, with no policy loaded."""
from math import isclose
import gzip
import hashlib
import json
from pathlib import Path

from bench_navigation_exit import Match, ROOT
from rmuc_arena.engine import arena_map


def score(path):
    result = json.loads((path.parent / 'result.json').read_text())
    if not result['is_complete_game'] or hashlib.sha256(path.read_bytes()).hexdigest() != result['trace_sha256']:
        raise ValueError(f'Invalid archive: {path}')
    side = result['job']['side']
    rival = 'red' if side == 'blue' else 'blue'
    spells = []
    current = None
    previous_time = None
    challenge_before_loss = 0.
    mutual_activation = 0.
    with gzip.open(path, 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            point = row['outpost']
            if point['owner'] != side or point['controller'] not in (side, rival):
                raise ValueError(f'Unexpected outpost in {path}')
            start, end = row['decision']['time'], row['time']
            if end <= start or (previous_time is not None and not isclose(start, previous_time)):
                raise ValueError(f'Broken sample timeline at {start} in {path}')
            previous_time = end
            active = set(point['active'])
            if active == {side, rival}:
                mutual_activation += end - start
            if point['controller'] == side:
                if rival in active:
                    challenge_before_loss += end - start
                current = None
            else:
                # Match the legacy scorer: assign the sampled controller to the
                # preceding interval. This approximates native sub-second timing.
                if current is None:
                    current = dict(start_s=start, end_s=end)
                    spells.append(current)
                current['end_s'] = end
    if previous_time is None:
        raise ValueError(f'Empty trace in {path}')
    for spell in spells:
        spell['duration_s'] = round(spell['end_s'] - spell['start_s'], 3)
        spell['regained'] = spell is not current
    return dict(game=path.parent.name, losses=len(spells),
                regains=sum(s['regained'] for s in spells),
                opposing_s=round(sum(s['duration_s'] for s in spells), 3),
                native_opposing_s=result['metrics']['enemy_control_s'],
                rival_active_while_owned_s=round(challenge_before_loss, 3),
                both_active_s=round(mutual_activation, 3), spells=spells)


def fixture(placements):
    zones = {z['id']: z for z in arena_map('rmuc2027')['zones']}
    robots = {k: dict(x=zones[v]['x'], y=zones[v]['y'], ammo=0) for k, v in placements.items()}
    match = Match(seed=42, map_name='rmuc2027', duration=30, training_scenario={'robots': robots})
    try:
        changes = []
        previous = None
        while match.time < 12:
            point = match.step({})['positions']['red_outpost']
            state = (point['controller'], point['control'], tuple(point['active']))
            if state != previous:
                changes.append((match.time, *state))
            previous = state
        return changes
    finally:
        match.close()


if __name__ == '__main__':
    groups = ['engineering_fresh_v1/games/conditional', 'staged_full_v3/games/cross']
    for group in groups:
        folder = ROOT / 'rm_runs' / ('radar27_adaptive_cross7_' + group)
        scores = [score(p) for p in sorted(folder.glob('*/trace.jsonl.gz'))]
        if len(scores) != 6:
            raise ValueError(f'Expected six archived games in {folder}')
        print(group, json.dumps(scores))
    for name, placements in [('empty', {}), ('visitor', {'blue-7': 'red_central'}),
                             ('both', {'blue-7': 'red_central', 'red-7': 'red_outpost'})]:
        print(name, json.dumps(fixture(placements)))
