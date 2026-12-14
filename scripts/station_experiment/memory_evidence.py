"""Descriptive evidence only, using the archived unarmed station replay."""
import json
import numpy as np
import torch
from .memory_audit import OUT, FEATURE_DIM, collect
from .cases import RUNS
from .memory_summary import summarize

@torch.inference_mode()
def audit():
    assert summarize()==json.loads((OUT/'summary.json').read_text())
    net=collect.network('ppo8192')
    data=np.load(OUT/'replay.npz')
    stats=[]
    profiles=[]
    for i in range(72):
        seed=261219000+100*(i//24)+(i%24)//2
        side=('red','blue')[i%2]
        r=json.loads((RUNS/'station_confirm_20261212_v1'/'traces'/f'{seed}-{side}-ppo8192.json').read_text())
        x,h,y=[torch.as_tensor(data[f'{i}_{j}']) for j in range(3)]
        assert len(h)>=5 and r['key']==f'{seed}-{side}'
        profiles.extend(x[0,:,2:FEATURE_DIM:3].numpy().round(5).tolist())
        x,h,y=x[:,:5],h[:5],y[0,:5]
        base=net(x,h)[0].mean[0]
        assert (base-y).norm(dim=-1).max()<1e-5
        mem=(net(x,h*0)[0].mean[0]-base).norm(dim=-1)[1:]
        a=x.clone()
        sl=slice(2,FEATURE_DIM,3)
        v=x[:,:,1:FEATURE_DIM:3].bool()
        a[:,1:,sl]=torch.where(v[:,1:]&v[:,:-1],x[:,:-1,sl],x[:,1:,sl])
        changed=(a-x).abs().amax(2)[0,1:]>1e-6
        age=(net(a,h)[0].mean[0]-base).norm(dim=-1)[1:]
        assert ((age>1e-5)==changed).all()
        stats.append([int(r['passed']),float(mem.mean()),float(age.mean()),int(changed.sum())])
    s=np.array(stats)
    _,freq=np.unique(profiles,axis=0,return_counts=True)
    rng=np.random.default_rng(20261213)
    reps=s.reshape(36,2,4)[rng.integers(36,size=(10000,36))].reshape(-1,72,4)
    out=dict(n_profiles=len(freq),most_common=int(freq.max()),frames=int(freq.sum()),age_changed_episodes=int((s[:,3]>0).sum()),age_changed_calls=int(s[:,3].sum()),memory_changed_episodes=int((s[:,1]>1e-5).sum()))
    for col,key in [(1,'memory'),(2,'age')]:
        t=s if col==1 else s[s[:,3]>0]
        sub=reps if col==1 else reps.copy()
        mask=np.ones(sub.shape[:2],bool) if col==1 else sub[:,:,3]>0
        diffs=[]
        for k in (1,0):
            vals=t[t[:,0]==k,col]
            out[f'{key}_{k}']=[len(vals),float(vals.mean())]
            pick=(sub[:,:,0]==k)&mask
            diffs.append((sub[:,:,col]*pick).sum(1)/np.maximum(1,pick.sum(1)))
        out[key+'_diff95']=np.quantile(diffs[0]-diffs[1],[.025,.975]).tolist()
    print(json.dumps(out,indent=2))
    (OUT/'evidence.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':audit()
