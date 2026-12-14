"""Real native BC/PPO smoke, explicitly excluded from formal pilot samples."""
import argparse
import json
from pathlib import Path
import random
import numpy as np
import torch
from rm_rl.continuous_recovery.model import load,save
from rm_rl.continuous_scratch.model import decode
from rm_rl.specialist7.boundary import DestinationGuard
from rm_rl.continuous_tasks.common import write,digest
from .common import ROOT
from .demonstrations import collect_one
from .training import imitation,optimize,load_data
from .parallel import Parallel
from .env import RecoveryEnv


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/radar/recovery_bootstrap_v1.json');p.add_argument('--out',required=True);a=p.parse_args()
    c=json.loads((ROOT/a.config).read_text());root=Path(a.out).resolve();root.mkdir(parents=True,exist_ok=True)
    c=dict(c,workers=2,sequence=16,rollout=32,ppo_epochs=1,train_seed_start=13600000)
    torch.set_num_threads(1);random.seed(42);np.random.seed(42);torch.manual_seed(42);original=digest(c['chase'])
    demo=[collect_one(c,dict(seed=13500000+i,side=side,course=course),str(root/'demonstrations')) for i,course in enumerate(('edge','near')) for side in ('red','blue')]
    if not all(r['metrics']['recovered'] for r in demo):raise RuntimeError('Smoke native demonstration failed')
    data=load_data(demo);model,_=load(c['chase']);before={k:p.detach().clone() for k,p in model.named_parameters()}
    optimizer=torch.optim.Adam(model.parameters(),lr=c['bc_learning_rate']);loss,_=imitation(model,data,c)
    optimizer.zero_grad();loss.backward();optimizer.step()
    env=RecoveryEnv(c);guard=DestinationGuard(env.guard);env.close();pool=Parallel(c);rows=pool.initial;h=torch.zeros(c['workers'],c['hidden'])
    roll={k:[] for k in ('obs','privileged','hidden','start','latent','logp','value','reward','done','active')}
    try:
        for _ in range(c['rollout']):
            obs=np.stack([r['obs'] for r in rows]);priv=np.stack([r['privileged'] for r in rows]);starts=np.array([r['rnn_reset'] for r in rows],np.float32)
            with torch.no_grad():d,v,nh=model(torch.from_numpy(obs)[None],h,torch.from_numpy(priv)[None],torch.from_numpy(starts)[None]);latent=d.sample()[0];lp=d.log_prob(latent[None])[0]
            following=pool.step(decode(latent.numpy(),obs));rewards=np.array([r['reward'] for r in following],np.float32)
            for j,r in enumerate(following):
                if r['truncated']:
                    with torch.no_grad():_,tv,_=model(torch.from_numpy(r['terminal_obs'])[None,None],nh[j:j+1],torch.from_numpy(r['terminal_privileged'])[None,None],torch.tensor([[float(r['terminal_reset'])]]))
                    rewards[j]+=c['gamma']*float(tv)
            sample=dict(obs=obs,privileged=priv,hidden=h.numpy(),start=starts,latent=latent.numpy(),logp=lp.numpy(),value=v[0].numpy(),reward=rewards,
                        done=np.array([r['done'] for r in following],np.float32),active=np.array([r['action_active'] for r in following],np.float32))
            for k,v_ in sample.items():roll[k].append(v_)
            rows=following;h=nh.detach()
        with torch.no_grad():_,last,_=model(torch.from_numpy(np.stack([r['obs'] for r in rows]))[None],h,torch.from_numpy(np.stack([r['privileged'] for r in rows]))[None],torch.tensor([[float(r['rnn_reset']) for r in rows]]))
        metrics=optimize(model,optimizer,c,{k:np.stack(v) for k,v in roll.items()},last[0].numpy(),guard,data,False)
    finally:pool.close()
    changes={prefix:sum(not torch.equal(p.detach(),before[name]) for name,p in model.named_parameters() if name.startswith(prefix)) for prefix in ('actor','rnn','encoder','semantic','critic')}
    passed=all(n>0 for n in changes.values()) and digest(c['chase'])==original
    save(root/'diagnostic.pt',model,c,'diagnostic-only',steps=64,smoke=True,formal_training_steps=0)
    receipt=dict(passed=passed,diagnostic_ppo_samples=64,formal_training_samples=0,supervised_updates=1,native_demonstrations=len(demo),changed_tensors=changes,frozen_chase_unchanged=digest(c['chase'])==original,metrics=metrics)
    write(root/'receipt.json',receipt);print(json.dumps(receipt),flush=True)
    if not passed:raise RuntimeError('BC/PPO smoke did not change intended independent parameters')


if __name__=='__main__':main()
