"""Sequence warm-start from existing protocol-only teacher demonstrations."""
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from .control import CommandState, apply_goal, SCALE


def datasets(c,guard):
    train=[];valid=[];centres=Counter();invalid=0;total=0
    for path in sorted(Path(c['warm_data']).rglob('*.npz')):
        with np.load(path) as d:
            f=d['features'];goals=d['goals'];times=d['time'];seed=int(d['seed'])
        state=CommandState(c['hysteresis']);xx=[];yy=[];masks=[]
        next_t=-1.
        for feature,goal,t in zip(f,goals,times):
            if t+1e-7<next_t:continue
            next_t=float(t)+.5
            xx.append(state.vector(feature[:318],float(t)))
            apply_goal(state,feature[:318],goal,float(t),guard)
            good=guard.valid(goal);invalid+=not good;total+=1
            masks.append(float(good));yy.append(np.arctanh(np.clip(2*goal/SCALE-1,-.999,.999)))
            if good:centres[tuple(np.round(goal,3))]+=1
        if len(xx)<c['sequence']+min(16,c['sequence']//2):continue
        # Whole seeds are held out; no random frame split across the same match.
        target=valid if seed%10 in (8,9) else train
        target.append((np.asarray(xx,np.float32),np.asarray(yy,np.float32),np.asarray(masks,np.float32)))
    if not train or not valid:raise ValueError('missing sequence warm-start split')
    points=np.array([p for p,_ in centres.most_common(c['components'])],np.float32)
    if len(points)!=c['components']:raise ValueError('not enough valid warm-start centres')
    return train,valid,points,dict(train_episodes=len(train),validation_episodes=len(valid),samples=total,invalid_target_fraction=invalid/max(total,1))


def batch(data,rng,count,length):
    xs=[];ys=[];ms=[]
    for _ in range(count):
        x,y,m=data[int(rng.integers(len(data)))];start=int(rng.integers(len(x)-length+1))
        xs.append(x[start:start+length]);ys.append(y[start:start+length]);ms.append(m[start:start+length])
    return tuple(torch.from_numpy(np.stack(z,axis=1)) for z in (xs,ys,ms))


def pretrain(model,c,guard,out,log):
    train,valid,points,receipt=datasets(c,guard)
    model.initialize_centres(points)
    optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
    rng=np.random.default_rng(c['seed']);best=float('inf');best_state=None
    # An unscored prefix warms up memory before the supervised sequence.
    burn=min(16,c['sequence']//2)
    for step in range(c['warm_steps']):
        x,y,mask=batch(train,rng,c['warm_batch'],c['sequence']+burn)
        dist,_,_=model(x,torch.zeros(c['warm_batch'],model.hidden))
        weights=mask[burn:];loss=-(dist.log_prob(y)[burn:]*weights).sum()/weights.sum().clamp_min(1)
        optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
        if (step+1)%50==0 or step+1==c['warm_steps']:
            with torch.no_grad():
                vx,vy,vm=batch(valid,np.random.default_rng(123),48,c['sequence']+burn)
                vd,_,_=model(vx,torch.zeros(48,model.hidden))
                val=(-(vd.log_prob(vy)[burn:]*vm[burn:]).sum()/vm[burn:].sum().clamp_min(1)).item()
                pred=(vd.sample(True).tanh()+1)*.5*torch.tensor(SCALE)
                target=(vy.tanh()+1)*.5*torch.tensor(SCALE)
                error=(pred-target).norm(dim=-1)[burn:][vm[burn:]>0]
                metrics=dict(stage='warm',step=step+1,loss=float(loss),validation_nll=val,
                             median_error_m=error.median().item(),within_1m=(error<=1).float().mean().item())
            log(metrics)
            if val<best:
                best=val;best_state={k:v.clone() for k,v in model.state_dict().items()}
                receipt.update(best_step=step+1,validation=metrics)
    model.load_state_dict(best_state)
    return receipt
