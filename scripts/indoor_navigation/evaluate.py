"""Fixed holdout evaluation only after all training artifacts are frozen."""
from indoor import *
import csv

def validate():
    freeze=read(ROOT/'freeze.json')
    manifest=read(ROOT/'manifest.json')
    assert manifest['plan']==sha(ROOT/'plan.json')
    assert sha(Path(__file__).with_name('indoor.py'))==read(ROOT/'plan.json')['source']
    assert len(freeze['model_hashes'])==12
    for key,val in freeze['model_hashes'].items():
        assert val==sha(ROOT/'models'/key/'model.pt')
    return freeze

def bench(net,x):
    # CPU batch one, per-call forward only, excluding preprocessing.
    h=None;times=[]
    with torch.inference_mode():
        for t in range(1100):
            if t%24==0:h=None
            q=x[t%len(x):t%len(x)+1,t%24:t%24+1]
            tic=time.perf_counter_ns()
            y,h=net(q,h)
            times.append((time.perf_counter_ns()-tic)/1e6)
            assert torch.isfinite(y).all()
    return float(np.percentile(times[100:],95))

def evaluate():
    torch.set_num_threads(1)
    freeze=validate()
    dest=ROOT/'episodes.csv'
    assert not dest.exists()
    report={}
    with np.load(ROOT/'demo.npz') as demo:x=torch.from_numpy(demo['obs'][:64].copy())
    for key in freeze['model_hashes']:
        report[key]=bench(load(ROOT/'models'/key/'model.pt'),x)
    save(ROOT/'latency.json',report)
    maps=dataset('test')
    ids=read(ROOT/'splits/test.json')
    assert ids==[canonical(m) for m in maps['wall']]
    with (ROOT/'episodes.tmp').open('w') as f:
        w=csv.writer(f)
        w.writerow(['model','seed','layout','condition','pair','success','seconds','collisions','timeout','p95_ms','error'])
        for key in freeze['model_hashes']:
            k,s=key.split('/')
            net=load(ROOT/'models'/key/'model.pt')
            for shift,name in enumerate(['standard','shifted']):
                # Chunk-specific, fixed independent streams, common to all models.
                chunks=[]
                for i in range(0,len(ids),256):
                    chunks.append(run({a:v[i:i+256] for a,v in maps.items()},19200+i,bool(shift),net))
                values=np.concatenate(chunks)
                for j,(ok,dt,hits) in enumerate(values):
                    w.writerow([k,s,j,name,f'{j}-{name}',ok,dt,hits,1-ok,report[key],''])
                print(key,name,values[:,0].sum(),flush=True)
    (ROOT/'episodes.tmp').rename(dest)
    save(ROOT/'checks/evaluation.json',dict(episodes=sha(dest),source=sha(__file__),freeze=sha(ROOT/'freeze.json')))
if __name__=='__main__':evaluate()
