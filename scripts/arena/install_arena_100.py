"""Build isolated Arena-1 v1.0.0 runtimes. Run from repository root."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'arena_ref'
SOURCE = REF / 'arena-1.0.0/app'
TUNNEL = REF / 'arena-tunnel-sentry-1.0.0/app'
REV = '0ae3ea1804cc71fa1f5800787c15f18e6ab30602'


def rules_for_2773(raw):
    rules = json.loads(raw)
    designs = rules['robot_designs']
    if '2773' in designs:
        raise ValueError('2773 already assigned')
    # Only carry the local mechanical delta. Keep v2 suspension/drive and SDK catalog.
    patch = json.loads((ROOT / 'configs/arena/2773_delta.json').read_bytes())
    designs['2773'] = {**designs['2771'], **patch}
    return json.dumps(rules, indent=2, ensure_ascii=False) + '\n'


def tunnel_sdk(code):
    # Only adjust navigation clearance for folded 2773 (0.46 m chassis).
    # Physics, wall dimensions and other robots' route graphs stay stock.
    changes = [
        ('key=(round(x*50),round(y*50))', 'key=(float(x),float(y))'),
        ('2 cm buckets are far below the 13 cm slope threshold.', 'Exact keys preserve terrain discontinuities.'),
        ('def _prepare_chapter4(arena,team,folded=True):',
         'def _prepare_chapter4(arena,team,folded=True,compact=False):'),
        ("key=(arena['layout_revision'],team,under)", "key=(arena['layout_revision'],team,under,compact)"),
        ("robot.get('transform_progress',0.0)>=.99);nodes",
         "robot.get('transform_progress',0.0)>=.99,robot.get('model_slot')==2773);nodes"),
        ("        a=w.get('rotation',0);boxes.append(",
         "        pad=.25 if compact and folded and w.get('kind')=='terrain_edge' else margin\n"
         "        a=w.get('rotation',0);boxes.append("),
        ("w['w']/2+margin,w['h']/2+margin", "w['w']/2+pad,w['h']/2+pad"),
    ]
    for old, new in changes:
        if code.count(old) != 1:
            raise RuntimeError('Unexpected SDK: ' + old)
        code = code.replace(old, new)
    return code


def preserve_examples():
    # Upstream no longer ships these examples. Keep only strategy source,
    # never the old simulator or its SDK, on the active import path.
    legacy = Path.home() / 'rm/arena-runtime/squashfs-root/resources/runtime/app/examples'
    old = REF / 'arena-0.8.0-beta.2/app/examples'
    examples = {
        'gpt61_sol_max_2027': (old, '1c7d84b2dc32cdf1e6c112cb8c3f2078f0789b6c7df44b12b8ccf4411cabf2ab'),
        'claude_opus55_xhigh_2027_hold': (legacy, 'c6593f79a9e2876cc81d61b31824642ee28693969468edb9c666623db066c4e3'),
        'claude_opus55_xhigh_2027_adaptive_2731': (legacy, '73e1d3de8fbecef2677287691b4c631c181948c782ef83ec6d9984657d37cf5e'),
        'claude_opus55_xhigh_2027_adaptive_2771_assault': (legacy, 'ae8075285496896ded24b7f4d89f1dbd893c28dc3653baeec31f008d5c128fae'),
    }
    for name, (folder, expected) in examples.items():
        dst = REF / 'legacy-strategies' / name / 'strategy.py'
        src = dst if dst.exists() else folder / name / 'strategy.py'
        if not src.is_file():
            print(f'Legacy example unavailable: {src}')
            continue
        data = src.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f'Legacy strategy differs: {src}')
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(data)


def main():
    preserve_examples()
    if not SOURCE.exists():
        subprocess.run(['git','clone','--depth','1','--branch','v1.0.0',
                        'https://github.com/RM-Arena/Arena-1.git',str(SOURCE)],check=True)
    if subprocess.check_output(['git','rev-parse','HEAD'],cwd=SOURCE,text=True).strip()!=REV:
        raise RuntimeError('Arena-1 revision mismatch')
    subprocess.run(['git','diff','--exit-code','HEAD'],cwd=SOURCE,check=True)
    build = ['cargo','build','--locked','--release','--manifest-path','simulation/Cargo.toml']
    subprocess.run(build,cwd=SOURCE,check=True)
    import sys
    sys.path.insert(0,str(ROOT))
    from rm_rl.specialist7.runtime import build as specialist
    specialist()
    for folder in ('rmuc_arena','config','simulation'):
        for src in (SOURCE/folder).rglob('*'):
            rel = src.relative_to(SOURCE)
            if 'target' in rel.parts or '__pycache__' in rel.parts or not src.is_file():
                continue
            data = src.read_bytes()
            if str(rel) == 'config/rules.json':
                data = rules_for_2773(data).encode()
            elif str(rel) == 'rmuc_arena/sdk.py':
                data = tunnel_sdk(data.decode()).encode()
            dst = TUNNEL/rel
            if dst.exists():
                if dst.read_bytes() != data:
                    raise RuntimeError(f'Existing runtime differs: {dst}')
            else:
                dst.parent.mkdir(exist_ok=True, parents=True)
                dst.write_bytes(data)
    subprocess.run(build,cwd=TUNNEL,check=True)


if __name__ == '__main__':
    main()
