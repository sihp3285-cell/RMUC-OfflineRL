"""Frozen unarmed navigation benchmark. No changes to the simulator or saved policies."""
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
import torch
from . import collect
from .cases import RUNS,read,write,weights,sha
from .memory_phase import OUT as SOURCE
from rm_rl.waypoint.protocol27 import FEATURE_DIM

OUT=RUNS/'station_age_test_20261213'
PLAN=read(SOURCE/'plan.json')
ARMS=('original','same_phase','cross_phase','zero')
def archive(case,wait):
    return SOURCE/f"{case['seed']}-{int(wait*100)}"

def paired(job):
    i,j=job
    case,wait=PLAN['cases'][i],PLAN['waits'][j]
    key=archive(case,wait)
    initial=read(key.with_suffix('.json'))
    with np.load(key.with_suffix('.npz')) as z:
        x,h=z['x'],z['h']
    model=collect.network('ppo8192')
    assert not model.training and FEATURE_DIM==318
    rows={}
    # A fixed derangement of layouts within each band, preserving side.
    donor=PLAN['cases'][i//12*12+(i+2)%12]
    for arm in ARMS:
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
        mask=np.zeros(366,bool)
        mask[2:FEATURE_DIM:3]=True
        if arm in ('same_phase','cross_phase'):
            k=j if arm=='same_phase' else (j+(1 if i%2==0 else 2))%3
            with np.load(archive(donor,PLAN['waits'][k]).with_suffix('.npz')) as z:
                profile=z['x'][:,mask].copy()
        flags=[]
        def record(_,args):
            obs,state=args
            t=len(flags)
            if arm=='original' or not any(flags):
                assert np.array_equal(obs.numpy()[0,0],x[t])
                assert np.array_equal(state.numpy()[0],h[t])
            alt=obs.clone()
            if arm=='zero':
                alt[...,mask]=0
            elif arm!='original':
                alt[...,mask]=torch.from_numpy(profile[t%len(profile)])
            assert torch.equal(alt[...,~mask],obs[...,~mask])
            flags.append(not torch.equal(alt,obs))
            return alt,state
        hook=model.register_forward_pre_hook(record)
        try:
            with patch.object(collect,'ProtocolAdapter',Warmup):
                r=collect.episode(case,'ppo8192')
        finally:hook.remove()
        assert initial['spawn']==r['startup']['position'] and initial['start']==r['startup']['time']
        if arm=='original':
            assert len(flags)==len(x) and initial['passed']==r['passed'] and initial['cost']==(r['completion_s'] or 60)
            ref=r['trace']
        def differs(field):
            return any(a[field]!=b[field] for a,b in zip(ref,r['trace']))
        rows[arm]=dict(passed=r['passed'],cost=r['completion_s'] or 60,calls=len(flags),
                       changed=sum(flags),proposal=differs('proposal'),published=differs('published'),
                       movement=differs('physical_after'),wraps=(len(flags)-1)//len(profile) if arm.endswith('phase') else 0)
        if not any(flags):assert ref==r['trace']
    write(OUT/(key.name+'.json'),dict(i=i,j=j,rows=rows))
    return key.name

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    assert sha(weights(collect.setup()[0])['ppo8192'])==PLAN['weight_sha256']
    jobs=[(i,j) for i in range(36) for j in range(3)]
    write(OUT/'plan.json',dict(source=sha(SOURCE/'plan.json'),weights=PLAN['weight_sha256'],
          arms=ARMS,n=len(jobs),primary='original minus same_phase success, paired by layout, two-sided sign flip at 0.05',
          secondary='cross_phase and zero; capped cost (60s); task completion requires 3s dwell',
          donor='next same-side layout per band; cycle donor trace when exhausted; cross shifts by +/- one phase',
          script=sha(__file__)))
    with ProcessPoolExecutor(8) as pool:
        for n,_ in enumerate(pool.map(paired,jobs),1):
            if not n%9:print(n,flush=True)
