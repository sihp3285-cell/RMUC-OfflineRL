"""Aggregate only. All comparisons are offline, never applied to the simulator."""
import json
import numpy as np
import torch
from .memory_audit import OUT,FEATURE_DIM,collect

@torch.inference_mode()
def summarize():
    collect.setup()
    m=collect.network('ppo8192')
    assert not m.training
    z=np.load(OUT/'replay.npz')
    stats={}
    age=slice(2,FEATURE_DIM,3)
    valid=slice(1,FEATURE_DIM,3)
    for i in range(72):
        x,h,y=[torch.as_tensor(z[f'{i}_{k}']) for k in range(3)]
        n=len(h)
        def pred(a,b):return m(a,b)[0].mean[0]
        base=pred(x,h)
        def add(name,d,mask):
            v=d[mask].norm(dim=-1).numpy()
            if len(v): stats.setdefault(name,[]).append(v)
        idx=torch.arange(n)
        add('control',base-y[0],idx>=0)
        add('initial_reset',pred(x,h*0)-base,idx==0)
        add('reset',pred(x,h*0)-base,idx>0)
        other=torch.as_tensor(z[f'{(i+2)%72}_1'])
        count=min(n,len(other))
        add('same_index_other_layout',pred(x[:,:count],other[:count])-base[:count],idx[:count]>0)
        add('output_step',base-base.roll(1,0),idx>0)
        for k in (1,3,5):
            b=torch.zeros_like(h)
            for j in range(k,0,-1):
                b=m(x.roll(j,1),b)[2]
            add(f'keep_{k}',pred(x,b)-base,idx>k)
        a=x.clone()
        v=x[:,:,valid].bool()
        both=v & v.roll(1,1)
        a[:,:,age]=torch.where(both,x[:,:,age].roll(1,1),x[:,:,age])
        changed=(a-x).abs().amax(2)[0]>1e-6
        original=m(x,h)[2]
        altered=m(a,h)[2]
        add('age_next_step',pred(x[:,1:],altered[:-1])-pred(x[:,1:],original[:-1]),((idx>0)&changed)[:-1])
        add('previous_valid_age',pred(a,h)-base,(idx>0)&changed)
        add('unchanged_age',pred(a,h)-base,(idx>0)&~changed)
    report={}
    for name,rows in stats.items():
        d=np.concatenate(rows)
        report[name]=dict(episodes=len(rows),n=len(d),median=float(np.median(d)),mean=float(d.mean()),p95=float(np.quantile(d,.95)),maximum=float(d.max()),above_1e_minus5=int((d>1e-5).sum()))
    return report
if __name__=='__main__':
    result=json.dumps(summarize(),indent=2)
    print(result)
    (OUT/'summary.json').write_text(result)
