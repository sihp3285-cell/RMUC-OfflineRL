"""Offline paired sensitivity on archived unarmed station cases only."""
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import torch
from . import collect, confirm
from .cases import RUNS, read
from rm_rl.waypoint.protocol27 import FEATURE_DIM

OUT=RUNS/'station_memory_20261213'
def replay(case):
    old=read(RUNS/'station_confirm_20261212_v1/traces'/f"{case['key']}-ppo8192.json")
    collect.setup()
    model=collect.network('ppo8192')
    rows=[]
    def record(_, args, result):
        rows.append((args[0].clone(),args[1].clone(),result[0].mean.clone()))
    hook=model.register_forward_hook(record)
    try:
        result=collect.episode(case,'ppo8192')
    finally:
        hook.remove()
    assert old['startup']['obs_sha256']==result['startup']['obs_sha256']
    assert old['trace']==result['trace'], case['key']
    return case['key'],[torch.cat(col,dim=1 if i!=1 else 0).numpy() for i,col in enumerate(zip(*rows))]
if __name__=='__main__':
    cases=list(confirm.fresh_cases())
    with ProcessPoolExecutor(3) as pool:
        data=list(pool.map(replay,cases))
    print('Matched',len(data),flush=True)
    np.savez_compressed(OUT/'replay.npz',**{f'{i}_{k}':a for i,(_,row) in enumerate(data) for k,a in enumerate(row)})
