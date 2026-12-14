"""Standalone indoor marker benchmark. No dependencies on the competition stack."""
from pathlib import Path
import hashlib, json, time, resource, sys, platform, subprocess
import numpy as np
import torch
from torch import nn

ROOT=Path('rm_runs/indoor_navigation/indoor_v1')
SEEDS=[17,43,89]
ARMS=['N0','N2','N1','N3']
MOVES=np.array([[-1,0],[1,0],[0,-1],[0,1],[0,0]])
CROP=np.mgrid[-3:4,-3:4].reshape(2,-1)
BASE=49+4+2+2+5+1
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(exist_ok=True,parents=True)
    p.write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def read(p):return json.loads(p.read_text())
def canonical(m):
    return min(np.packbits(np.rot90(a,k)).tobytes() for a in (m,m[:,::-1]) for k in range(4)).hex()

def generate(n,seed):
    rng=np.random.default_rng(seed)
    # Layouts with scattered furniture and a short partition. BFS only for curation and teaching.
    maps=[]; starts=[]; goals=[]; distances=[]; keys=set()
    while len(maps)<n:
        wall=rng.random((13,13))<rng.uniform(.09,.22)
        wall[[0,-1]]=True;wall[:,[0,-1]]=True
        y,x=rng.integers(2,9,size=2)
        wall[y,x:x+rng.integers(2,5)]=True
        if rng.random()<.5:wall=wall.T.copy()
        key=canonical(wall)
        if key in keys:continue
        goal=rng.choice(np.argwhere(~wall))
        d=np.full(wall.shape,99,np.int16);d[tuple(goal)]=0
        for j in range(1,20):
            a=d[1:-1,1:-1]
            near=np.minimum(np.minimum(d[2:,1:-1],d[:-2,1:-1]),np.minimum(d[1:-1,2:],d[1:-1,:-2]))
            a[(near==j-1)&(a==99)&~wall[1:-1,1:-1]]=j
        opts=np.argwhere((d>=6)&(d<=16))
        if not len(opts):continue
        start=rng.choice(opts)
        # Complete the table for training perturbations.
        for j in range(20,80):
            near=np.minimum(np.minimum(d[2:,1:-1],d[:-2,1:-1]),np.minimum(d[1:-1,2:],d[1:-1,:-2]))
            new=(near==j-1)&(a==99)&~wall[1:-1,1:-1]
            if not new.any():break
            a[new]=j
        keys.add(key);maps.append(wall);starts.append(start);goals.append(goal);distances.append(d)
    return dict(wall=np.stack(maps),start=np.stack(starts),goal=np.stack(goals),dist=np.stack(distances))

def schedule(n,T,seed,shift):
    rng=np.random.default_rng(seed)
    # Each scan arrives once. Choose most recent source timestamp received so far.
    delay=rng.integers(2 if shift else 0,6 if shift else 3,(T,n))
    loss=rng.random((T,n))<(.15 if shift else .05)
    arrive=np.arange(T)[:,None]+delay
    arrive[loss]=T+1
    stamp=np.full((T,n),-1)
    for t in range(T):
        stamp[t]=np.where(arrive[:t+1]<=t,np.arange(t+1)[:,None],-1).max(0)
    noise=rng.gumbel(size=(T,n,5)).astype('f')
    return stamp,noise,arrive

def run(data,seed,shift=False,net=None):
    teach=net is None
    T=24 if teach else 60
    n=len(data['wall']);ix=np.arange(n); pos=data['start'].copy();goal=data['goal']
    padded=np.pad(data['wall'],((0,0),(3,3),(3,3)),constant_values=True)
    stamp,noise,arrival=schedule(n,T,seed,shift)
    rng=np.random.default_rng(seed+1)
    hist=np.empty((T,n,2),int)
    X=[];Y=[];actions=[];mask=[]
    prev=np.zeros((n,5));delta=np.zeros_like(pos)
    dwell=np.zeros(n,int);done=np.zeros(n,bool);cost=np.full(n,60);hits=np.zeros(n,int)
    state=None
    for t in range(T):
        hist[t]=pos
        valid=stamp[t]>=0
        p=hist[stamp[t].clip(0),ix]+3
        scan=padded[ix[:,None],p[:,0,None]+CROP[0],p[:,1,None]+CROP[1]]&valid[:,None]
        options=pos[:,None,:]+MOVES
        block=data['wall'][ix[:,None],options[:,:,0],options[:,:,1]]
        age=np.where(valid,np.minimum(t-stamp[t],10)/10,0.)
        obs=np.column_stack([scan,block[:,:4],(goal-pos)/5,delta,prev,valid,age]).astype('f')
        if teach:
            ds=data['dist'][ix[:,None],options[:,:,0],options[:,:,1]]
            best=ds.min(1,keepdims=True)==ds
            label=best/best.sum(1,keepdims=True)
            random=(rng.random(n)<.12)&(pos!=goal).any(1)
            act=(rng.random((n,5))-2*np.where(random[:,None],block,~best)).argmax(1)
            X.append(obs);Y.append(label.astype('f'));actions.append(act);mask.append(~done)
        else:
            with torch.inference_mode():
                logits,state=net(torch.from_numpy(obs[:,None]),state)
                act=(logits[:,0].numpy()+.55*noise[t]).argmax(1)
        clash=block[ix,act]
        hits+=clash&~done
        delta=MOVES[act].copy();delta[clash|done]=0
        pos=pos+delta
        prev=np.eye(5)[act]
        stopped=(act==4)&(pos==goal).all(1)
        dwell=np.where(stopped,dwell+1,0)
        cost[(dwell==3)&~done]=t+1
        done|=dwell>=3
    if teach:
        return dict(obs=np.stack(X,1),label=np.stack(Y,1),action=np.stack(actions,1),mask=np.stack(mask,1),
                    source=stamp.T,arrival=arrival.T,step=np.arange(T),position=hist.transpose(1,0,2))
    return np.column_stack([done,cost,hits])

class Policy(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        if kind=='N2':self.clock=nn.Sequential(nn.Linear(1,16),nn.Tanh(),nn.Linear(16,16),nn.Tanh())
        self.enc=nn.Sequential(nn.Linear(BASE+int(kind!='N1' and kind!='N2'),112 if kind=='N2' else 128),nn.ReLU())
        if kind=='N3':
            self.core=nn.Sequential(nn.Linear(128,320),nn.ReLU(),nn.Linear(320,176),nn.ReLU())
        else:self.core=nn.GRU(128,128,batch_first=True)
        self.out=nn.Linear(176 if kind=='N3' else 128,5)
    def forward(self,x,h=None):
        z=self.enc(x[...,:BASE] if self.kind in ('N1','N2') else x)
        if self.kind=='N2':z=torch.cat([z,self.clock(x[...,BASE:])],-1)
        if self.kind=='N3':z=self.core(z)
        else:z,h=self.core(z,h)
        return self.out(z),h

def load(p):
    ck=torch.load(p,map_location='cpu',weights_only=True)
    model=Policy(ck['kind']);model.load_state_dict(ck['weights'])
    return model.eval()
def dataset(name):
    p=ROOT/'splits'/f'{name}.npz'
    assert sha(p)==read(ROOT/'plan.json')['hashes'][name]
    with np.load(p) as z:return dict(z)
def loss(m,x,y,w):
    logits,_=m(x)
    return (-(logits.log_softmax(2)*y).sum(2)*w).sum()/w.sum()
def prepare():
    split=ROOT/'splits';split.mkdir(parents=True,exist_ok=True)
    assert not (ROOT/'plan.json').exists()
    keys=set();hashes={}
    for key,n,seed in [('train',4096,12131),('dev',384,12132),('test',2048,12133)]:
        data=generate(n,seed)
        ids=[canonical(a) for a in data['wall']]
        assert len(set(ids))==n and not keys.intersection(ids)
        keys.update(ids)
        if key!='train':del data['dist']
        p=split/f'{key}.npz'
        np.savez_compressed(p,**data);hashes[key]=sha(p)
        save(split/f'{key}.json',ids)
    torch.manual_seed(111)
    probe=generate(128,9091)
    batch=run(probe,20261213)
    x,y,w=[torch.from_numpy(batch[k]) for k in ('obs','label','mask')]
    model=Policy('N0')
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    before=model.out.weight.detach().clone()
    t=time.perf_counter()
    for _ in range(5):
        opt.zero_grad();l=loss(model,x,y,w);l.backward()
        assert all(torch.isfinite(p.grad).all() for p in model.parameters());opt.step()
    duration=(time.perf_counter()-t)/5
    assert not torch.equal(before,model.out.weight)
    check=ROOT/'checks';check.mkdir(exist_ok=True)
    torch.save(dict(kind='N0',weights=model.state_dict()),check/'smoke.pt')
    other=load(check/'smoke.pt')
    assert torch.equal(model(x)[0],other(x)[0])
    assert np.array_equal(run(probe,51,net=model),run(probe,51,net=other))
    save(check/'smoke.json',dict(layouts=len(keys),batch_seconds=duration,peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        before=hashlib.sha256(before.numpy().tobytes()).hexdigest(),after=hashlib.sha256(model.out.weight.detach().numpy().tobytes()).hexdigest(),reload=True))
    plan=dict(hashes=hashes,seeds=SEEDS,arms=ARMS,epochs=16,batch=128,lr=.003,checkpoints=[4,8,12,16],
        primary='N2 - N0, standard test, paired layout mean over 3 seeds',alpha=.05,power=.8,
        gate=dict(delta=.05,ci_low_positive=True,positive_seeds=2,collision_increase=0,p95_ms=2),
        budget='2048 independent test maps fixed. Exploratory if power estimate needs more.',
        select='dev standard: most successes, then least capped seconds, then earliest epoch',
        timing='one CPU thread, batch 1, 100 warmups then 1000 forwards, P95',
        task='1m grid, dt 1s, radius .5m, speed <=.05 m/s by 3 consecutive stays, limit 60s, blocked move counts collision',
        conditions='standard delay 0..2 steps, 5% missing; shifted 2..5, 15% missing; fixed noise temperature .55',
        bootstrap='20000 paired resamples by layout, percentile 95%',source=sha(__file__))
    save(ROOT/'plan.json',plan)
    train=dataset('train')
    demo=run(train,7713)
    u=demo['source'];t=demo['step'][None,:]
    assert (u<=t).all() and (np.diff(u,axis=1)>=0).all()
    assert ((np.take_along_axis(demo['arrival'],u.clip(0),axis=1)<=t)|(u<0)).all()
    assert np.allclose(demo['label'].sum(2),1)
    np.savez_compressed(ROOT/'demo.npz',**demo)
    save(ROOT/'manifest.json',dict(plan=sha(ROOT/'plan.json'),demo=sha(ROOT/'demo.npz'),active=int(demo['mask'].sum()),
        python=sys.version,numpy=np.__version__,torch=str(torch.__version__),platform=platform.platform(),
        commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),device='CPU'))
    print(read(check/'smoke.json'),read(ROOT/'manifest.json'))
if __name__=='__main__':prepare()
