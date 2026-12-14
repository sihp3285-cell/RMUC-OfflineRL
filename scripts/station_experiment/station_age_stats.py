"""Paired finite benchmark results and conditional, layout-level uncertainty."""
import hashlib,json
from pathlib import Path
from collections import Counter
import numpy as np
from .memory_paired_stats import exact_signflip

ROOT=Path('rm_runs/station_age_test_20261213')
def read(p):return json.loads(p.read_text())
def aggregate():
    plan=read(ROOT/'plan.json')
    assert hashlib.sha256(Path(__file__).with_name('station_age_test.py').read_bytes()).hexdigest()==plan['script']
    rows=sorted([read(p) for p in ROOT.glob('26*-*.json')],key=lambda d:(d['i'],d['j']))
    assert [(d['i'],d['j']) for d in rows]==[(i,j) for i in range(36) for j in range(3)]
    assert len(rows)==plan['n']
    def v(arm,k):return np.array([s['rows'][arm][k] for s in rows])
    a=v('original','passed')
    c=v('original','cost')
    assert a.reshape(36,3).sum(0).tolist()==[24,27,30]
    rng=np.random.default_rng(261213)
    idx=(rng.integers(12,size=(50000,3,12))+np.arange(3)[None,:,None]*12).reshape(-1,36)
    out={}
    for arm in plan['arms']:
        b=v(arm,'passed')
        t=v(arm,'cost')
        d=a.astype(int)-b
        group=d.reshape(36,3).sum(1)
        ci=lambda z:np.percentile(z.reshape(36,3).mean(1)[idx].mean(1),[2.5,97.5]).tolist()
        changed=v(arm,'changed')>0
        assert not (d[~changed]!=0).any()
        out[arm]=dict(passed=int(b.sum()),cost=float(t.mean()),calls=int(v(arm,'calls').sum()),
             changed_calls=int(v(arm,'changed').sum()),changed_cases=int(changed.sum()),
             wrapped=int((v(arm,'wraps')>0).sum()),pass_per_phase=b.reshape(36,3).sum(0).tolist(),
             original_only=int((d>0).sum()),alternative_only=int((d<0).sum()),
             both_pass=int((a&b).sum()),both_fail=int((~a&~b).sum()),
             net_success=float(d.mean()),ci=ci(d),p=exact_signflip(group),
             layouts_affected=int((d.reshape(36,3)!=0).any(1).sum()),
             cost_saving=float((t-c).mean()),cost_saving_ci=ci(t-c),
             cost_changes=int((t!=c).sum()),layout_counts=dict(Counter(map(str,group))),
             **{k:int(v(arm,k).sum()) for k in ('proposal','published','movement')})
    return out
if __name__=='__main__':
    result=json.dumps(aggregate(),indent=2,allow_nan=False)
    (ROOT/'summary.json').write_text(result+'\n')
    print(result)
