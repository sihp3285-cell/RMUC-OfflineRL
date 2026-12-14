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
import numpy as np
from rm_rl.continuous_tasks.common import ROOT,write,digest
from rm_rl.fullmatch_pilot7.run import one as before_one,report,event,verify
from rm_rl.recovery_supervisor7.run import one as repaired_one

LABELS={'new_recovery':'修复前','resources_return':'需求＋回位'}


def one(c,job,label,signature):
    if label=='new_recovery':return before_one(c,job,label,signature)
    if label=='resources_return':return repaired_one(c,job,label,signature)
    raise ValueError(label)


def summary(rows):
    result=report(rows)
    for label,s in result.items():
        ms=[r['metrics'] for r in rows if r['policy']==label]
        s.update(total_deaths=sum(m['deaths'] for m in ms),
            mean_damage=float(np.mean([m['damage_dealt'] for m in ms])),
            mean_damage_per_alive_min=float(np.mean([m['damage_dealt_per_alive_min'] for m in ms])),
            pooled_damage_per_alive_min=60*sum(m['damage_dealt'] for m in ms)/max(1e-8,sum(m['alive_time_s'] for m in ms)),
            mean_enemy_control_fraction=float(np.mean([m['enemy_control_fraction'] for m in ms])),
            damage_min=min(m['damage_dealt'] for m in ms),damage_max=max(m['damage_dealt'] for m in ms))
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();c=json.loads(Path(a.config).read_text())
    root=Path(c['output']);root.mkdir(parents=True,exist_ok=True);lock=(root/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    parent=Path(c['parent_repair_run']);hashes=json.loads((parent/'manifest.json').read_text())['hashes'].copy()
    paths=list((ROOT/'rm_rl/recovery_fullprobe7').glob('*.py'))+[Path(a.config).resolve(),parent/'selected_repair.json']
    for path in paths:hashes[str(path)]=digest(path)
    signature=hashlib.sha256(json.dumps(dict(config=c,hashes=hashes),sort_keys=True).encode()).hexdigest()
    if (root/'manifest.json').exists():
        if json.loads((root/'manifest.json').read_text())['signature']!=signature:raise ValueError('Changed full probe')
    else:
        write(root/'manifest.json',dict(signature=signature,hashes=hashes))
        shutil.copytree(ROOT/'rm_rl/recovery_fullprobe7',root/'source/recovery_fullprobe7',ignore=shutil.ignore_patterns('__pycache__'))
    verify(c);write(root/'resolved_config.json',c);write(root/'RUNNING',dict(pid=os.getpid(),purpose='fresh_seed_small_full_probe'))
    total=len(c['conditions'])*len(c['systems']);assert total==12
    write(root/'plan.json',dict(new_full_games=total,conditions=c['conditions'],systems=c['systems'],labels=LABELS,
        full_duration_s=420,selected_options=dict(return_enabled=True,route_enabled=False),fresh_games_both_systems=True,
        training=False,automatic_promotion=False,old50_resumed=False,independent_final_test=False))
    rows=[]
    try:
        event(root,status='full_match_running',completed=0,total=total)
        with ProcessPoolExecutor(max_workers=c['eval_workers'],mp_context=mp.get_context('spawn')) as pool:
            fs=[pool.submit(one,c,job,label,signature) for job in c['conditions'] for label in c['systems']]
            for f in as_completed(fs):
                rows.append(f.result());write(root/'results.json',rows);write(root/'summary_partial.json',summary(rows))
                event(root,status='full_match_running',completed=len(rows),total=total,last=dict(job=rows[-1]['job'],label=rows[-1]['policy'],win=rows[-1]['metrics']['win']))
        verify(c)
        for r in rows:
            m=r['metrics'];assert r['is_complete_game'] and m['finished']
            assert m['all_ground_range_m']==7 and not m['all_ground_aircraft_attack']
        s=summary(rows);write(root/'summary.json',s)
        write(root/'complete.json',dict(n=len(rows),summary=s,promoted=False))
        event(root,status='complete',completed=len(rows),total=total)
    except BaseException:
        write(root/'failure.json',dict(error=traceback.format_exc()));event(root,status='failed',error=traceback.format_exc());raise
    finally:(root/'RUNNING').unlink(missing_ok=True)


if __name__=='__main__':main()
