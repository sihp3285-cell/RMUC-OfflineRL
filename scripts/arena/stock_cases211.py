"""One-shot Arena-1 stock opponents. Run with python -m scripts.arena.stock_cases211."""
import argparse
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.tunnel_sentry7 import action_audit as audit
from rm_rl.tunnel_sentry7.runtime import TUNNEL_RUNTIME
from scripts.arena import eval_tunnel_sentry7 as ev

OUT = ROOT / 'rm_runs/arena100_stock_cases211'
MODELS = {
    'tunnel_forward_v1': ('tunnel_forward7_2773_32k_20261223/tunnel_forward_best.pt',
                          'e55c4d79b1b764634b3a29e9a58d38fa892f782fd72bdf6bc3bc92d500f7cf28'),
    'r2_minibatch_final': ('train_v4_r2_scoped_minibatch_17920_s0_20261227/tunnel_forward_final.pt',
                           'd72d7c42094d2bf92650835f3bfc8287cbcef26ed5d3024a746a3398a7c98975')}
HASHES = audit.RESERVED_HASHES


def plan():
    cfg = json.loads((ROOT/'configs/radar/adaptive_cross7_engineering_fresh_v1.json').read_bytes())
    cfg['opponents'] = {}
    frozen = {ROOT/'rm_runs'/path: sha for path, sha in MODELS.values()}
    frozen[Path(cfg['baseline'])] = '73e1d3de8fbecef2677287691b4c631c181948c782ef83ec6d9984657d37cf5e'
    specs = []
    for i, (name, sha) in enumerate(HASHES.items()):
        path = audit.EXAMPLES/name/'strategy.py'
        frozen[path] = sha
        cfg['opponents'][name] = str(path)
        for j, side in enumerate(('red','blue')):
            specs.append(dict(suite='stock_case', opponent=name, teammate='strategy3_baseline',
                              link='reference', chassis_perturb=False, side=side, seed=45071000+2*i+j))
    for path, sha in frozen.items():
        if digest(path) != sha:
            raise ValueError(path)
    files = [Path(__file__), Path(ev.__file__), *TUNNEL_RUNTIME.glob('config/*.json'),
             TUNNEL_RUNTIME/'simulation/target/release/rmuc-sim', *TUNNEL_RUNTIME.glob('rmuc_arena/*.py'),
             *ROOT.glob('rm_rl/**/*.py')]
    manifest = dict(protocol='stock_case_only_no_cache', systems=list(MODELS), specs=specs,
                    projections=['legacy','scoped'], config=cfg,
                    hashes={str(f):digest(f) for f in [*frozen,*files]})
    return manifest


def game(job):
    cfg, name, spec, signature = job
    path = cfg['opponents'][spec['opponent']]
    if Path(path) != audit.EXAMPLES/spec['opponent']/'strategy.py' or digest(Path(path)) != HASHES[spec['opponent']]:
        raise ValueError('unexpected stock strategy')
    cfg = dict(cfg, opponents={spec['opponent']:path})
    original = audit.profile
    def select(p):
        if str(p) == path and digest(Path(p)) == HASHES[spec['opponent']]:
            return 'stock_case'
        return original(p)
    v1, r2 = [str(ROOT/'rm_runs'/p) for p, _ in MODELS.values()]
    candidate = name == 'r2_minibatch_final'
    with patch.object(audit, 'profile', select):
        row = ev._run_tunnel_game((cfg,name,spec,cfg['baseline'],OUT,signature,v1,None,
                                   r2 if candidate else None,'scoped' if candidate else 'legacy'))
    row['benchmark'] = 'stock_opponent_vs_project_team'
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    manifest = plan()
    if not args.execute:
        print(manifest['specs'], 'consumed:', OUT.exists())
        return
    from rm_rl.tunnel_sentry7.eval_cache import fingerprint, index_rows
    OUT.mkdir(exist_ok=False)
    sig = fingerprint(manifest)
    write(OUT/'manifest.json', dict(manifest, signature=sig))
    write(OUT/'specs.json', manifest['specs'])
    ally = manifest['config']['baseline']
    write(OUT/'pool.json', dict(teammates=[dict(id='strategy3_baseline', source_path=ally,
                                                  sha256=manifest['hashes'][ally])]))
    jobs = []
    for name in MODELS:
        for spec in manifest['specs']:
            folder = OUT/name/spec['suite']/(spec['opponent']+'__with__'+spec['teammate'])
            folder.mkdir(parents=True, exist_ok=True)
            write(folder/'manifest.json', dict(signature=sig, hashes=manifest['hashes'], systems=list(MODELS)))
            jobs.append((manifest['config'], name, spec, sig))
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context('spawn')) as ex:
        rows = list(ex.map(game,jobs))
    index_rows(manifest['specs'], list(MODELS), rows)
    write(OUT/'episodes.json',rows)
    print({name:sum(r['metrics']['win'] for r in rows if r['system']==name) for name in MODELS})


if __name__ == '__main__':
    main()
