"""Resumable experiment director. User PAUSE prevents dependent work."""
import argparse
import fcntl
import json
import os
import shutil
import time
from pathlib import Path
from .common import ROOT, digest, fingerprint, write
from .evaluate import evaluate, selection
from .train import train_phase
from .report import build


def main():
    p = argparse.ArgumentParser(); p.add_argument('--config', required=True); p.add_argument('--resume', action='store_true')
    args = p.parse_args(); c = json.loads(Path(args.config).read_text()); root = ROOT/c['output']; root.mkdir(parents=True, exist_ok=True)
    lock = (root/'run.lock').open('w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if digest(c['source']) != c['source_sha256']: raise ValueError('Original source weights changed')
    signature, hashes = fingerprint(c)
    manifest = dict(config=c, fingerprint=signature, hashes=hashes,
                    total_training_budget=sum(s['steps'] for s in c['phases']), final_full_games=144, final_short_episodes=192)
    if (root/'manifest.json').exists():
        if not args.resume or json.loads((root/'manifest.json').read_text()) != manifest:
            raise ValueError('Existing experiment: resume requires unchanged sources/config')
    else:
        write(root/'manifest.json', manifest)
        archive = root/'source'; archive.mkdir(exist_ok=True)
        for name in hashes:
            path = Path(name)
            if path.suffix == '.py' and path.is_relative_to(ROOT):
                dest = archive/path.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(path, dest)
    if args.resume: (root/'PAUSE').unlink(missing_ok=True)
    write(root/'RUNNING', dict(pid=os.getpid(), started=time.time(), fingerprint=signature))
    def log(**row):
        row.setdefault('time', time.time())
        with (root/'events.jsonl').open('a') as f: f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
        write(root/'progress.json', row)
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), flush=True)
    def paused():
        if (root/'PAUSE').exists(): log(status='paused'); return True
        return False
    try:
        log(status='baseline_validation', note='Frozen original under the new tasks; no weight updates')
        baseline = evaluate(c, {'original': c['source']}, 'dev_short', root/'baseline_short', signature)['original']
        if paused(): return
        evaluate(c, {'original': c['source']}, 'dev_full', root/'baseline_full', signature)
        if paused(): return
        branches = []
        for spec in c['phases'][:2]:
            result = train_phase(c, spec, c['source'], root, signature, baseline, log)
            if result['status'] == 'paused': return
            if result['status'] == 'complete': branches.append(result)
            if paused(): return
        if not branches:
            log(status='needs_analysis', reason='Neither initial training seed passed execution and combat preservation gates'); return
        chosen = max(branches, key=lambda r: r['selection']['score'])
        write(root/'branch_selection.json', dict(branches=branches, chosen=chosen))
        candidates = [chosen]
        for spec in c['phases'][2:]:
            result = train_phase(c, spec, chosen['checkpoint'], root, signature, baseline, log)
            if result['status'] == 'paused': return
            if result['status'] != 'complete':
                log(status='needs_analysis', reason='Integrated stage failed development gates', result=result); return
            chosen = result; candidates.append(result)
            if paused(): return
        selected = max(candidates, key=lambda r: r['selection']['score'])
        target = root/'selected.pt'
        if not target.exists(): shutil.copy2(selected['checkpoint'], target)
        if digest(target) != digest(selected['checkpoint']): raise ValueError('Frozen selected checkpoint changed')
        write(root/'selected.json', dict(selected=selected, candidates=candidates, sha256=digest(target),
            rule='Best eligible full-checked development checkpoint; test set untouched until selection'))
        checkpoints = dict(new=str(target), original=c['source'], v3=c['v3'])
        log(status='final_short', selected=selected)
        evaluate(c, checkpoints, 'test_short', root/'test_short', signature)
        if paused(): return
        log(status='final_full', games=144)
        evaluate(c, checkpoints, 'test_full', root/'test_full', signature)
        if paused(): return
        report = build(root)
        log(status='complete', selected=str(target), report=str(root/'comparison.json'), paired_conditions=report['full']['original']['paired_conditions'])
    except BaseException as exc:
        log(status='failed', error=repr(exc)); raise
    finally:
        (root/'RUNNING').unlink(missing_ok=True)


if __name__ == '__main__': main()
