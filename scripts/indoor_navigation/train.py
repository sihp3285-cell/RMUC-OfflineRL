"""Train without reading test episodes."""
from indoor import *
from concurrent.futures import ProcessPoolExecutor

def worker(job):
    kind,seed=job
    cfg=read(ROOT/'plan.json')
    assert cfg['source']==sha(Path(__file__).with_name('indoor.py'))
    torch.set_num_threads(1)
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=Policy(kind)
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'])
    dest=ROOT/'models'/kind/str(seed)
    dest.mkdir(parents=True,exist_ok=True)
    dev=dataset('dev')
    with np.load(ROOT/'demo.npz') as f:x,y,w=[torch.from_numpy(f[k]) for k in ('obs','label','mask')]
    best=(-1,-1e9);curve=[];start=time.perf_counter()
    before=model.out.weight.detach().clone()
    for epoch in range(1,cfg['epochs']+1):
        model.train();losses=[]
        for batch in rng.permutation(len(x)).reshape(-1,cfg['batch']):
            opt.zero_grad(set_to_none=True)
            l=loss(model,x[batch],y[batch],w[batch])
            l.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();losses.append(l.item())
        row=dict(epoch=epoch,loss=float(np.mean(losses)))
        if epoch in cfg['checkpoints']:
            model.eval()
            metrics=run(dev,8841,net=model)
            score=(int(metrics[:,0].sum()),-float(metrics[:,1].mean()))
            row.update(dev_pass=score[0],cost=-score[1])
            if score>best:
                best=score;selected=epoch
                torch.save(dict(weights=model.state_dict(),kind=kind,seed=seed,epoch=epoch),dest/'model.pt')
                np.save(dest/'dev.npy',metrics)
        curve.append(row)
    net=load(dest/'model.pt')
    assert not torch.equal(before,net.out.weight)
    assert np.array_equal(run(dev,8841,net=net),np.load(dest/'dev.npy'))
    stats=dict(kind=kind,seed=seed,epochs=cfg['epochs'],updates=len(x)//cfg['batch']*cfg['epochs'],
        params=sum(p.numel() for p in net.parameters()),elapsed=time.perf_counter()-start,
        peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,selected=selected,dev_pass=best[0],
        sha256=sha(dest/'model.pt'),curve=curve)
    save(dest/'training.json',stats)
    print(kind,seed,selected,best,round(stats['elapsed'],1),flush=True)
    return stats['sha256']

if __name__=='__main__':
    torch.set_num_threads(1)
    meta=read(ROOT/'manifest.json')
    assert meta['demo']==sha(ROOT/'demo.npz') and meta['plan']==sha(ROOT/'plan.json')
    assert not (ROOT/'freeze.json').exists()
    jobs=[(k,s) for s in SEEDS for k in ARMS]
    with ProcessPoolExecutor(4,max_tasks_per_child=1) if sys.version_info>=(3,11) else ProcessPoolExecutor(4) as pool:
        hashes=list(pool.map(worker,jobs))
    d=np.stack([np.load(ROOT/'models'/'N2'/str(s)/'dev.npy')[:,0]-np.load(ROOT/'models'/'N0'/str(s)/'dev.npy')[:,0] for s in SEEDS])
    variance=float(d.mean(0).var(ddof=1))
    required=int(np.ceil(variance*(1.96+.842)**2/.05**2))
    save(ROOT/'freeze.json',dict(train_source=sha(__file__),model_hashes={f'{k}/{s}':h for (k,s),h in zip(jobs,hashes)},
        dev_discordance=float((d!=0).mean()),dev_pair_variance=variance,required_approx=required,
        test_n=2048,detectable_delta=2.802*(variance/2048)**.5))
