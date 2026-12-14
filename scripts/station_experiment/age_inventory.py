"""Offline archive audit. Report only pooled age-vector repeat counts."""
from pathlib import Path
import json,gzip,hashlib
from collections import Counter
import numpy as np
from rm_rl.waypoint.protocol27 import FIELD_INDEX,FIELDS,MESSAGES

R=Path('rm_runs')
out=R/'station_memory_20261213'
def read(p): return json.loads(p.read_text())
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(p):
    with gzip.open(p) as f:
        for l in f: yield json.loads(l)
full=R/'station_fullmatch_20261212/games'
names=sorted(next(rows(next(full.glob('*/*/trace.jsonl.gz'))))['received_fields'])
ids=[FIELD_INDEX[k] for k in names]
assert len(ids)==53 and len(FIELDS)==106
def trip(x):return x[:,:318].reshape(-1,106,3)
z=np.load(out/'replay.npz')
single=[trip(z[f'{i}_0'][0]) for i in range(72)]
ref=single[0][0,:,2]
def counts(a):return Counter(map(bytes,np.ascontiguousarray(a,dtype=np.float32)))
def summary(blocks):
    x=np.concatenate(blocks)
    a=x[:,:,2]
    assert np.isfinite(a).all()
    c=counts(a.round(5))
    top,n=c.most_common(1)[0]
    r=ref if len(a[0])==106 else ref[ids]
    return dict(groups=len(blocks),n=len(a),unique=len(c),top=n,pct=round(100*n/len(a),3),
                exact_unique=len(counts(a)),exact_top=max(counts(a).values()),
                baseline_count=c[bytes(r.round(5))],with_valid_top=max(counts(x[:,:,1:].round(5)).values()),
                consecutive_equal=sum(int(np.all(np.diff(b[:,:,2].round(5),axis=0)==0,axis=1).sum()) for b in blocks))
report={}
def add(name,blocks):
    report[name]=summary(blocks)
    if blocks[0].shape[1]==106:
        report[name+'_53']=summary([b[:,ids] for b in blocks])
add('single',single)
add('single_first',[b[:1] for b in single])
add('single_after_first',[b[1:] for b in single])
add('single_one_side',single[::2])
add('single_unique_observations',[trip(np.unique(np.concatenate([z[f'{i}_0'][0] for i in range(72)]),axis=0))])
bc=[]
for e in read(R/'radar27_goal_contract7_aggressive_v2/recovery/stages/near/demonstrations/selected.json'):
    p=Path(e['data_file'])
    assert digest(p)==e['data_sha256']
    with np.load(p) as d:bc.append(trip(d['obs'][d['weight']>0]))
add('bc',bc)
wide=[trip(np.load(p)['obs']) for p in sorted((R/'radar_recovery_width_20261123/train').glob('*.npz'))]
add('width',wide)
def game(p,sha):
    assert digest(p)==sha
    result=[]
    for row in rows(p):
        f=row['received_fields']
        assert sorted(f)==names
        result.append([[0,int(f[k]['valid']),f[k]['age_s']/5] for k in names])
    assert len(result)==420
    return np.asarray(result,np.float32)
games=[]
for v in sorted(full.iterdir()):
    if not v.is_dir():continue
    g=[game(p,read(p.parent/'result.json')['trace_sha256']) for p in sorted(v.glob('*/trace.jsonl.gz'))]
    add(v.name,g)
    games.extend(g)
add('full',games)
old=read(R/'radar_stability_20261124/validated.json')['pairs']
g=[game(Path(e['stable']['trace']),e['stable']['trace_sha256']) for e in old]
add('old_all',g)
add('old_reference',[b for b,e in zip(g,old) if e['profile']=='reference'])
for k,d in report.items():print(k,*[d[a] for a in ['n','unique','top','pct','exact_unique','exact_top','baseline_count','with_valid_top']])
(out/'age_inventory.json').write_text(json.dumps(report,indent=2))
# Timestamp-only null model: no payloads, physics, controller or model.
import random
from collections import defaultdict
cfg=read(Path('configs/radar/adaptive_cross7_engineering_fresh_v1.json'))['sensor']
def clock_only(seed,start,n,loss):
    rng=random.Random(seed)
    next_sample=defaultdict(float)
    last={}
    due=defaultdict(list)
    ages=[]
    for t in range(start+(n-1)*20+1):
        now=t/20
        for cmd,(_,hz,route) in MESSAGES.items():
            if now+1e-8<next_sample[cmd]:continue
            next_sample[cmd]=(int(now*hz+1e-8)+1)/hz
            hops=2 if route=='relay' else 1
            if any(rng.random()<loss for _ in range(hops)):continue
            # Mirror the simulator RNG consumption even at zero noise.
            for _ in range({0xa01:8,0x203:2,0x20b:6}.get(cmd,0)):rng.gauss(0,0)
            due[t+int(np.ceil(20*hops*cfg['latency_s']))].append((cmd,t))
        last.update(due[t])
        if t>=start and (t-start)%20==0:
            ages.append([min(100,t-last.get(int(f.channel,16),-100))/100 for f in FIELDS])
    return np.asarray(ages,np.float32)
cmp=Counter()
for i,b in enumerate(single):
    seed=261219000+100*(i//24)+(i%24)//2
    side=('red','blue')[i%2]
    tr=read(R/f'station_confirm_20261212_v1/traces/{seed}-{side}-ppo8192.json')
    start=round(tr['startup']['time']*20)
    times=[step['t'] for step in tr['trace'] if step['received'] is not None and step['phase']!='failed']
    assert len(times)==len(b)
    for label,loss in [('timestamp_only',cfg['loss']),('lossless',0.)]:
        raw=clock_only(seed+193,start,max(times)+1,loss)[times]
        raw[:,FIELD_INDEX["ally.7.hp"]]=0  # synthetic station request in collect.episode
        cmp[label+'_matches_observed']+=int((raw==b[:,:,2]).all(1).sum())
        cmp[label+'_matches_mode']+=int((raw==ref).all(1).sum())
cmp['abc_identical_triples']=sum(np.array_equal(a,b) and np.array_equal(a,c) for a,b,c in zip(games[:6],games[6:12],games[12:]))
cmp['distinct_game_age_sequences']=len({hashlib.sha256(x[:,:,2].tobytes()).digest() for x in games})
cmp['bc_unique_first_modes']=len(counts(np.stack([x[0,:,2] for x in bc])))
cmp['bc_mean_within_mode_pct']=100*float(np.mean([max(counts(x[:,:,2]).values())/len(x) for x in bc]))
cmp['single_mean_within_mode_pct']=100*float(np.mean([max(counts(x[:,:,2]).values())/len(x) for x in single]))
print(cmp)
(out/'age_checks.json').write_text(json.dumps(cmp,indent=2))
keep=[k for k in ids if k!=FIELD_INDEX["ally.7.hp"]]
for name,blocks in [('single',single),('bc',bc),('width',wide),('full',games),('old',g)]:
    ind=keep if blocks[0].shape[1]==106 else [ids.index(k) for k in keep]
    a=np.concatenate(blocks)[:,ind,2]
    c=counts(a)
    print(name,len(keep),len(c),max(c.values()),c[bytes(ref[keep])])
    report[name+'_exclude_injected']=dict(fields=len(keep),unique=len(c),top=max(c.values()),single_mode_count=c[bytes(ref[keep])])
(out/'age_inventory.json').write_text(json.dumps(report,indent=2))
