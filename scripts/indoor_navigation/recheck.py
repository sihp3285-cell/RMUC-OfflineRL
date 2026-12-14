"""Second calculation from raw CSV, independent of report and model implementation."""
from pathlib import Path
from collections import defaultdict
import json,csv,statistics as st,random,hashlib
import numpy as np
R=Path('rm_runs/indoor_navigation/indoor_v1')
def audit():
    ids=[]
    for part in ['train','dev','test']:
        rows=json.loads((R/'splits'/f'{part}.json').read_text())
        with np.load(R/'splits'/f'{part}.npz') as z:
            for i,m in enumerate(z['wall']):
                variants=[np.rot90(o,t) for o in (m,m[::-1]) for t in range(4)]
                assert min(np.packbits(v).tobytes().hex() for v in variants)==rows[i]
                assert not m[tuple(z['start'][i])] and not m[tuple(z['goal'][i])]
        ids.extend(rows)
    assert len(ids)==len(set(ids))==6528
    with np.load(R/'demo.npz') as z, np.load(R/'splits/train.npz') as data:
        a=z['action'];p=z['position'];m=z['mask']
        t=z['source'];labels=z['label'];obs=z['obs']
        assert np.isfinite(obs).all()
        for j in range(24):
            arrived=z['arrival']<=j
            assert np.array_equal(t[:,j],np.where(arrived,np.arange(24),-1).max(1))
            assert np.array_equal(obs[:,j,-2],t[:,j]>=0)
            assert np.allclose(obs[:,j,-1],np.where(t[:,j]>=0,np.minimum(j-t[:,j],10)/10,0))
        ix=np.arange(len(a))[:,None]
        y,x=p.transpose(2,0,1)
        dist=data['dist']
        D=np.stack([dist[ix,y+dy,x+dx] for dy,dx in [(-1,0),(1,0),(0,-1),(0,1),(0,0)]],2)
        assert np.array_equal(labels>0,D==D.min(2,keepdims=True))
        assert (np.diff(m.astype(int),axis=1)<=0).all()
    scores=defaultdict(list);d=defaultdict(int);seen=set()
    with (R/'episodes.csv').open() as f:
        for row in csv.DictReader(f):
            k,s,j,c=[row[x] for x in ['model','seed','layout','condition']]
            key=(k,int(s),int(j),c)
            assert key not in seen and row['error']=='' and row['pair']==j+'-'+c
            seen.add(key)
            a,b,h,t=map(int,[row[x] for x in ('success','seconds','collisions','timeout')])
            assert 0<b<=60 and t==1-a and (a or b==60) and 0<=h<=b
            scores[k+'_'+c].append((a,b,int(h>0)))
            d[c,int(j)]+=a*{'N2':1,'N0':-1,'N1':0,'N3':0}[k]
    assert seen=={(k,s,j,c) for k in ['N0','N1','N2','N3'] for s in (17,43,89) for j in range(2048) for c in ['standard','shifted']}
    means={k:list(map(st.mean,zip(*v))) for k,v in scores.items()}
    results={}
    for c in ['standard','shifted']:
        diff=[d[c,j]/3 for j in range(2048)]
        results[c]=[st.mean(diff),st.stdev(diff)/len(diff)**.5]
    return dict(unique_maps=len(ids),episodes=len(seen),means=means,delta_and_se=results)
if __name__=='__main__':
    out=audit()
    (R/'checks/recount.json').write_text(json.dumps(out,indent=2))
    print(out['episodes'],out['delta_and_se'])
