"""Versioned receipts and compact, observation-equivalent engine transport."""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def setup(c):
    for p in (c['app'], str(Path(c['app']) / 'rmuc_arena')):
        if p not in sys.path:
            sys.path.insert(0, p)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(c):
    paths = list((ROOT / 'rm_rl/continuous_tasks').glob('*.py'))
    paths += list((ROOT / 'rm_rl/continuous_scratch').glob('*.py'))
    paths += list((ROOT / 'rm_rl/continuous').glob('*.py'))
    paths += list((ROOT / 'rm_rl/waypoint').glob('*.py'))
    paths += [Path(c['baseline']), Path(c['source']), Path(c['v3']),
              Path(c['app']) / 'config/rules.json',
              Path(c['app']) / 'simulation/target/release/rmuc-sim',
              Path(c['app']) / 'rmuc_arena/engine.py', Path(c['app']) / 'rmuc_arena/sdk.py']
    paths += list(map(Path, c['opponents'].values()))
    hashes = {str(p): digest(p) for p in sorted(set(paths))}
    signature = hashlib.sha256(json.dumps(dict(config=c, hashes=hashes), sort_keys=True).encode()).hexdigest()
    return signature, hashes


class Observations:
    """Each viewer owns a map copy; native policies cannot affect another viewer."""
    def __init__(self, match, viewers):
        self.match, self.viewers = match, viewers
        self.static = [json.loads(match.observation_static()) for _ in viewers]
        self.signature = [hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest() for x in self.static]

    def get(self):
        _, lines = self.match.observations(self.viewers, static=False)
        return [{**json.loads(line), **static} for line, static in zip(lines, self.static)]

    def verify(self):
        for obj, expected in zip(self.static, self.signature):
            if hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest() != expected:
                raise RuntimeError('A native strategy mutated its cached static map')


def patch_search(module, rate):
    from rm_rl.continuous_scratch.local_search import search_when_unobserved
    original = module.weapon
    def weapon(robot, ctx, **kwargs):
        shot = original(robot, ctx, **kwargs)
        if shot.get('aim') is not None:
            return shot
        return search_when_unobserved(robot, ctx.obs.get('enemies', []), shot, rate)[0]
    module.weapon = weapon
