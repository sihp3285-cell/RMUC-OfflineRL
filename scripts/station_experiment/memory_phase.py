"""P3 independent, unarmed single-robot navigation. Vary only the initial wait."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import math
import random
import numpy as np
from . import collect
from .cases import RUNS, BANDS, write, distance, sha, weights
OUT=RUNS/'station_memory_phase_20261213'
WAITS=(0.,.25,.50)

def layouts():
    _,guard,zone=collect.setup()
    planner=collect.motion.Planner(guard)
    for j,(group,(lo,hi)) in enumerate(BANDS.items()):
        for i in range(12):
            seed=261213700+j*100+i
            rng=random.Random(seed)
            for _ in range(5000):
                xy=[rng.uniform(.65,13.6),rng.uniform(.65,14.35)]
                if lo<=distance(xy,zone)<hi and guard.valid(xy) and planner.safe.valid(xy):
                    break
            else: raise ValueError(seed)
            yield dict(key=str(seed),seed=seed,side=('red','blue')[i%2],group=group,
                       heading=rng.uniform(-math.pi,math.pi),xy=xy,last_raw=None,last_goal=None)

def trial(job):
    case,wait=job
    adapter=collect.ProtocolAdapter
    class Warmup(adapter):
        ready=None
        def observe(self,frame):
            fields=super().observe(frame)
            if self.ready is None and collect.localization(fields) is not None:
                self.ready=frame['time']+wait
            if self.ready is not None and frame['time']+1e-7<self.ready:
                return np.zeros_like(fields)
            return fields
    captures=[]
    def record(_,args):
        captures.append([a.detach().numpy().copy().reshape(-1) for a in args])
    hook=collect.network('ppo8192').register_forward_pre_hook(record)
    try:
        with patch.object(collect,'ProtocolAdapter',Warmup):
            r=collect.episode(case,'ppo8192')
    finally:
        hook.remove()
    x,h=map(np.stack,zip(*captures))
    assert len(x)>0 and not h[0].any()
    path=OUT/f"{case['seed']}-{int(wait*100)}"
    np.savez_compressed(str(path)+'.npz',x=x,h=h)
    row=dict(seed=case['seed'],wait=wait,passed=r['passed'],cost=r['completion_s'] or 60,
             start=r['startup']['time'],spawn=r['startup']['position'],calls=len(x))
    write(path.with_suffix('.json'),row)
    return row

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    cases=list(layouts())
    write(OUT/'plan.json',dict(cases=cases,waits=WAITS,weight_sha256=sha(weights(collect.setup()[0])['ppo8192']),
          primary='paired completion difference at +0.50s vs 0, failure cost 60s; +0.25s descriptive'))
    with ProcessPoolExecutor(5) as pool:
        for i,r in enumerate(pool.map(trial,[(c,t) for c in cases for t in WAITS])):
            if (i+1)%18==0:print(i+1,flush=True)
