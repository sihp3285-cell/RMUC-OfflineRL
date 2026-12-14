"""Offline ridge diagnostics of the pre-call state. Never feeds back into navigation."""
from pathlib import Path
import json
import math
import numpy as np

ROOT=Path('rm_runs')
OUT=ROOT/'station_memory_phase_20261213'
def load_original():
    with np.load(ROOT/'station_memory_20261213/replay.npz') as f:
        return [(f[f'{i}_0'][0],f[f'{i}_1']) for i in range(72)]

def ages(x):
    v=x[:,1:318:3]
    return 5*(x[:,2:318:3]*v).sum(1)/v.sum(1)

def data(records):
    tables=[]
    for i,(x,h) in enumerate(records):
        assert x.shape==(len(h),366) and h.shape[1]==128 and not h[0].any()
        # Local displacement recorded at the previous call, and its average valid age.
        y=np.column_stack([np.log1p(np.arange(len(x))),np.linalg.norm(x[:,330:332]*5,axis=1),ages(x)])
        y[1:,1:]=y[:-1,1:].copy()
        if len(x)>2: tables.append((x[2:],h[2:],y[2:],np.full(len(x)-2,i)))
    return tuple(np.concatenate(t).astype(float) for t in zip(*tables))

def features(d):
    x,h,y,g=d
    return {'current':x,'state':h,'both':np.column_stack([x,h])}

def fit(x,y,g):
    # Equal total weight per episode. No test statistics or hyperparameter search.
    _,keys,n=np.unique(g,return_inverse=True,return_counts=True)
    w=1/n[keys]
    w/=w.mean()
    a,b=[np.average(t,axis=0,weights=w) for t in (x,y)]
    scale=np.sqrt(np.average((x-a)**2,axis=0,weights=w))
    keep=scale>1e-6
    def norm(t):return ((t-a)[:,keep]/scale[keep]).clip(-10,10)
    z=norm(x)
    beta=np.linalg.solve((z.T*w)@z+10*np.eye(z.shape[1]),(z.T*w)@(y-b))
    return lambda t:norm(t)@beta+b

def scores(d,preds):
    y,g=d[2:]
    _,keys,n=np.unique(g,return_inverse=True,return_counts=True)
    w=1/n[keys]
    def avg(t):return np.average(t,axis=0,weights=w)
    var=avg((y-avg(y))**2)
    return {k:dict(r2=(1-avg((p-y)**2)/var).round(5).tolist(),mae=avg(abs(p-y)).round(6).tolist()) for k,p in preds.items()}

def evaluate():
    orig=load_original()
    d=data(orig)
    fold=(d[3].astype(int)//2)%6
    f=features(d)
    preds={k:np.zeros_like(d[2]) for k in f}
    for j in range(6):
        test=fold==j
        assert not set(d[3][test]//2)&set(d[3][~test]//2)
        for k,v in f.items():
            preds[k][test]=fit(v[~test],d[2][~test],d[3][~test])(v[test])
    report=dict(targets=['log1p_call_index','prior_displacement_m','prior_mean_valid_age_s'],
                original_cv=scores(d,preds),original_rows=len(f['state']))
    print('cv',report,flush=True)
    models={k:fit(v,d[2],d[3]) for k,v in f.items()}
    seen={row.tobytes() for x,h in orig for row in x[:,2:318:3].round(5).copy()}
    plan=json.loads((OUT/'plan.json').read_text())
    rng=np.random.default_rng(261213)
    idx=(rng.integers(0,12,(20000,3,12))+np.arange(3)[None,:,None]*12).reshape(-1,36)
    for wait in plan['waits']:
        entries=[]; rec=[]
        for c in plan['cases']:
            path=OUT/f"{c['seed']}-{int(wait*100)}"
            row=json.loads(path.with_suffix('.json').read_text())
            assert row['seed']==c['seed'] and row['wait']==wait
            entries.append(row)
            with np.load(path.with_suffix('.npz')) as z: rec.append((z['x'],z['h']))
        test=data(rec)
        x=np.concatenate([x for x,h in rec])
        novel=sum(row.tobytes() not in seen for row in x[:,2:318:3].round(5).copy())
        p={k:models[k](v) for k,v in features(test).items()}
        assert len(np.unique(test[3]))==36
        # An oracle for the same target, only to test label alignment.
        check=np.concatenate([ages(x)[1:-1] for x,h in rec])
        assert np.allclose(check,test[2][:,2])
        y=np.array([[r['passed'],r['cost']] for r in entries],float)
        if not wait:base=y;ref=entries
        diff=y-base
        assert all(abs(a['start']-b['start']-wait)<1e-6 for a,b in zip(entries,ref))
        gains=int(sum(diff[:,0]>0));losses=int(sum(diff[:,0]<0));n=gains+losses
        report[str(wait)]=dict(probes=scores(test,p),probe_rows=len(test[2]),calls=len(x),
            novel_profiles_calls=novel,passed=int(y[:,0].sum()),mean_cost=y[:,1].mean(),
            max_spawn_shift=max(math.dist(a['spawn'],b['spawn']) for a,b in zip(entries,ref)),
            gained=gains,lost=losses,delta=diff.mean(0).tolist(),
            p=min(1.,2*sum(math.comb(n,k) for k in range(min(gains,losses)+1))/2**n),
            ci=np.quantile(diff[idx].mean(1),[.025,.975],axis=0).tolist())
    (OUT/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    for t in plan['waits']: print(t,report[str(t)])

if __name__=='__main__':evaluate()
