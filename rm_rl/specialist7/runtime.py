"""Versioned Arena copy, exact height cache, explicit per-episode state reset."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from rm_rl.continuous_tasks.common import ROOT, digest, write

RUNTIME = ROOT / 'arena_ref/arena-specialist7-1.0.0/app'
ORIGINAL = ROOT / 'arena_ref/arena-1.0.0/app'


def build():
    receipt = RUNTIME / 'specialist_runtime.json'
    if receipt.exists():
        value = json.loads(receipt.read_text())
        for path, expected in value['files'].items():
            if digest(RUNTIME / path) != expected: raise ValueError('Versioned runtime changed: ' + path)
        return str(RUNTIME)
    target = RUNTIME / 'rmuc_arena'; target.mkdir(parents=True, exist_ok=True)
    for path in (ORIGINAL / 'rmuc_arena').glob('*.py'):
        shutil.copy2(path, target / path.name)
    (RUNTIME / 'config').mkdir(exist_ok=True)
    for path in (ORIGINAL / 'config').glob('*.json'):
        shutil.copy2(path, RUNTIME / 'config' / path.name)
    binary = RUNTIME / 'simulation/target/release/rmuc-sim'; binary.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ORIGINAL / 'simulation/target/release/rmuc-sim', binary)
    sdk = target / 'sdk.py'; code = sdk.read_text()
    old = 'key=(round(x*50),round(y*50))'
    if code.count(old) != 1: raise ValueError('Unrecognized SDK height cache')
    code = code.replace(old, 'key=(float(x),float(y))')
    code = code.replace('# every caller. 2 cm buckets are far below the 13 cm slope threshold.',
                        '# every caller. Exact coordinate keys preserve terrain discontinuities.')
    sdk.write_text(code)
    files = list(target.glob('*.py')) + list((RUNTIME / 'config').glob('*.json')) + [binary]
    value = dict(schema='specialist7-runtime-v1', original_sdk_sha256=digest(ORIGINAL / 'rmuc_arena/sdk.py'),
                 height_cache='exact float coordinate pair, bounded existing capacity',
                 files={str(p.relative_to(RUNTIME)): digest(p) for p in files})
    write(receipt, value)
    return str(RUNTIME)


def setup(c):
    path = str(Path(c['app']).resolve())
    if path != str(RUNTIME): raise ValueError('Specialist runs require the isolated runtime')
    if os.environ.get('RMUC_RESOURCE_ROOT') not in (None, '', path):
        raise ValueError('RMUC_RESOURCE_ROOT points at another runtime')
    for name in ('sdk', 'rmuc_arena.engine', 'rmuc_arena.paths'):
        module = sys.modules.get(name)
        if module is not None and not str(Path(module.__file__).resolve()).startswith(path + '/'):
            raise RuntimeError('Mixed Arena runtimes in one interpreter: ' + name)
    for p in (path, str(Path(path) / 'rmuc_arena')):
        if p not in sys.path: sys.path.insert(0, p)


def reset_caches():
    import sdk
    for name in ('_NAV_GRAPHS', '_NAV_ROUTE_COSTS', '_AIM_CACHE', '_LOB_CACHE'):
        getattr(sdk, name).clear()


def fingerprint(c):
    paths = list((ROOT / 'rm_rl/specialist7').glob('*.py'))
    for folder in ('continuous', 'continuous_scratch', 'continuous_tasks', 'continuous_recovery', 'waypoint'):
        paths += list((ROOT / 'rm_rl' / folder).glob('*.py'))
    paths += list((RUNTIME / 'rmuc_arena').glob('*.py'))
    paths += [RUNTIME / 'config/rules.json', RUNTIME / 'simulation/target/release/rmuc-sim',
              Path(c['baseline']), Path(c['chase']), Path(c['source']), Path(c['v3']), Path(c['old_recovery'])]
    paths += [Path(p) for p in c['opponents'].values()]
    hashes = {str(p.resolve()): digest(p) for p in sorted(set(paths))}
    signature = hashlib.sha256(json.dumps(dict(config=c, hashes=hashes), sort_keys=True).encode()).hexdigest()
    return signature, hashes


def verify_manifest(c):
    path=Path(c['output'])/'manifest.json'
    if not path.exists():return
    manifest=json.loads(path.read_text())
    changed=[p for p,h in manifest['hashes'].items() if digest(p)!=h]
    if changed:raise RuntimeError('Frozen run dependency changed: '+repr(changed))
