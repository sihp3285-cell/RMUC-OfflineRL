import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import traceback
from rm_rl.continuous_tasks.common import ROOT,write,digest
from rm_rl.fullmatch_pilot7.run import one,event,verify
from rm_rl.recovery_fullprobe7.run import summary

LABELS={'new_recovery':'本轮训练（8192恢复）','resources_return':'本轮训练＋修复',
        'current':'上一轮追击＋新恢复（6144）','v3':'V3'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=json.loads(Path(a.config).read_text())
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=True);lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    source=Path(c['source_probe']);assert (source/'complete.json').exists()
    imported=json.loads((source/'results.json').read_text());assert len(imported)==12
    hashes=json.loads((source/'manifest.json').read_text())['hashes'].copy()
    paths=list((ROOT/'rm_rl/recovery_fullcompare7').glob('*.py'))+[Path(a.config).resolve(),source/'manifest.json',source/'results.json']
    for path in paths:hashes[str(path)]=digest(path)
    for r in imported:
        j=r['job'];path=source/'games'/r['policy']/f"{j['opponent']}-{j['seed']}-{j['side']}"/'trace.jsonl.gz'
        if digest(path)!=r['trace_sha256']:raise RuntimeError('Imported trace changed')
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    if (root/'manifest.json').exists():
        if json.loads((root/'manifest.json').read_text())['signature']!=signature:raise ValueError('Changed comparison')
    else:
        write(root/'manifest.json',dict(signature=signature,hashes=hashes))
        shutil.copytree(ROOT/'rm_rl/recovery_fullcompare7',root/'source/recovery_fullcompare7',ignore=shutil.ignore_patterns('__pycache__'))
    verify(c);write(root/'resolved_config.json',c);write(root/'imported_results.json',dict(source=str(source),new_games=False,rows=imported))
    write(root/'RUNNING',dict(pid=os.getpid(),purpose='four_system_full_match_comparison'))
    write(root/'plan.json',dict(new_full_games=12,imported_full_games=12,total_comparison_games=24,conditions=c['conditions'],labels=LABELS,
        new_systems=['current','v3'],training=False,automatic_promotion=False,old50_resumed=False,independent_final_test=False))
    rows=[]
    try:
        write(root/'results.json',imported);write(root/'summary_partial.json',summary(imported))
        event(root,status='full_match_running',completed=0,total=12,imported=12,total_comparison=24)
        with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
            fs=[pool.submit(one,c,job,label,signature) for job in c['conditions'] for label in ['current','v3']]
            for f in as_completed(fs):
                rows.append(f.result());write(root/'results.json',imported+rows);write(root/'new_results.json',rows);write(root/'summary_partial.json',summary(imported+rows))
                event(root,status='full_match_running',completed=len(rows),total=12,imported=12,last=dict(job=rows[-1]['job'],label=rows[-1]['policy'],win=rows[-1]['metrics']['win']))
        verify(c);allrows=imported+rows
        assert len(allrows)==24 and len({(r['policy'],json.dumps(r['job'],sort_keys=True)) for r in allrows})==24
        for r in allrows:
            assert r['metrics']['finished'] and r['is_complete_game']
            assert r['metrics']['all_ground_range_m']==7 and not r['metrics']['all_ground_aircraft_attack']
        s=summary(allrows);write(root/'summary.json',s);write(root/'complete.json',dict(n=24,new_full_games=12,imported_full_games=12,summary=s,promoted=False))
        event(root,status='complete',completed=12,total=12,imported=12,total_comparison=24)
    except BaseException:
        write(root/'failure.json',dict(error=traceback.format_exc()));event(root,status='failed',error=traceback.format_exc());raise
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
