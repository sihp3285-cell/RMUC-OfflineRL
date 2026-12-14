"""Paired comparison clustered by mirrored layout; positive differences favor normal."""
import json
from collections import Counter
from pathlib import Path
import numpy as np
OUT=Path('rm_runs/station_memory_p1_20261213')

def exact_signflip(values):
    counts=Counter({0:1})
    for v in map(int,values):
        updated=Counter()
        for k,n in counts.items():
            updated[k+v]+=n
            updated[k-v]+=n
        counts=updated
    return sum(n for k,n in counts.items() if abs(k)>=abs(sum(values)))/2**len(values)

def summary(rows):
    rows=sorted(rows,key=lambda r:(r['seed'],r['side']))
    assert len(rows)==72
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['seed']==b['seed'] and a['group']==b['group'] and a['side']!=b['side']
    assert len(set(r['seed'] for r in rows))==36
    assert all(len(set(r['group'] for r in rows[i:i+24]))==1 for i in (0,24,48))
    def vec(arm,key):return np.array([r[arm][key] for r in rows],float)
    a,b=vec('normal','success'),vec('reset','success')
    out={'pair_counts':dict(Counter(f'{int(i)}{int(j)}' for i,j in zip(a,b)))}
    rng=np.random.default_rng(20261213)
    idx=(rng.integers(12,size=(20000,3,12))+np.arange(3)[None,:,None]*12).reshape(20000,36)
    for key in ['success','cost','stalled']:
        normal,reset=[vec(arm,key) for arm in ('normal','reset')]
        delta=(normal-reset)*(1 if key=='success' else -1)
        grouped=delta.reshape(36,2).mean(1)
        samples=grouped[idx].mean(1)
        out[key]=dict(normal_mean=normal.mean(),reset_mean=reset.mean(),benefit=delta.mean(),
                      ci95=np.percentile(samples,[2.5,97.5]).tolist(),
                      layouts_positive=int((grouped>0).sum()),layouts_negative=int((grouped<0).sum()))
        if key=='success':
            out[key]['p_two_sided']=exact_signflip((2*grouped).astype(int))
    both=(a*b)>0
    out['both_pass_costs']=[vec(arm,'cost')[both].mean() for arm in ('normal','reset')]
    return out

if __name__=='__main__':
    result=summary([json.loads(p.read_text()) for p in OUT.glob('26*-*.json')])
    print(json.dumps(result,indent=2))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2))
