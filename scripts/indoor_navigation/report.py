from indoor import *
import csv
from evaluate import validate

def ci(d):
    rng=np.random.default_rng(20261213)
    return np.percentile(np.concatenate([d[rng.integers(len(d),size=(500,len(d)))].mean(1) for _ in range(40)]),[2.5,97.5]).tolist()

def report():
    freeze=validate()
    chk=read(ROOT/'checks/recount.json')
    assert read(ROOT/'checks/evaluation.json')['episodes']==sha(ROOT/'episodes.csv')
    Z=np.full((2,4,3,2048,4),np.nan)
    with (ROOT/'episodes.csv').open() as f:
        for r in csv.DictReader(f):
            k=(int(r['condition']=='shifted'),int(r['model'][1]),SEEDS.index(int(r['seed'])),int(r['layout']))
            Z[k]=list(map(int,[r[x] for x in ['success','seconds','collisions','timeout']]))
    assert np.isfinite(Z).all()
    out={}
    for cond,d in zip(['standard','shifted'],Z):
        models={}
        for j,v in enumerate(d):
            name=f'N{j}'
            ok,cost,hits,timeout=v.transpose(2,0,1)
            delta=(ok-d[0,:,:,0])
            trials=[read(ROOT/'models'/name/str(s)/'training.json') for s in SEEDS]
            p95=max(read(ROOT/'latency.json')[f'{name}/{s}'] for s in SEEDS)
            assert np.allclose([ok.mean(),cost.mean(),(hits>0).mean()],chk['means'][name+'_'+cond])
            models[name]=dict(successes=int(ok.sum()),rate=ok.mean(),seed_rates=ok.mean(1).tolist(),mean_s=cost.mean(),
                collided=(hits>0).mean(),timeout=timeout.mean(),p95_max=p95,params=trials[0]['params'],
                time_s=sum(t['elapsed'] for t in trials),peak_kib=max(t['peak_rss_kb'] for t in trials),
                delta=delta.mean(),interval=ci(delta.mean(0)),better_seeds=int((delta.mean(1)>0).sum()))
        assert abs(models['N2']['delta']-chk['delta_and_se'][cond][0])<1e-10
        out[cond]=models
    base=out['standard']['N0'];cand=out['standard']['N2']
    out['gate']=dict(effect=bool(cand['delta']>=.05),ci=bool(cand['interval'][0]>0),
        seeds=cand['better_seeds']>=2,collision=bool(cand['collided']<=base['collided']),latency=cand['p95_max']<=2)
    out['promote']=all(out['gate'].values())
    save(ROOT/'summary.json',out)
    for cond in ['standard','shifted']:
        for name,v in out[cond].items():
            print(cond,name,v)
    print(out['gate'])
if __name__=='__main__':report()
