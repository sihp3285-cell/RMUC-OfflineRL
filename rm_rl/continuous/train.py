"""Run warm-start, recurrent PPO pilot, and independent full-match evaluation.

python -m rm_rl.continuous.train --config configs/radar/continuous_pilot_v1.json
Checkpoints resume at completed PPO updates, restarting unfinished matches.
"""
import argparse
import fcntl
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np
import torch
from .control import MapGuard
from .model import Policy,coordinates,advantages
from .runtime import config,write,fingerprint,Parallel,stack
from .warm import pretrain


class PauseRequested(Exception):
    pass


def save(path,model,c,signature,**extra):
    path=Path(path);tmp=path.with_suffix('.tmp')
    torch.save(dict(state_dict=model.state_dict(),config=c,fingerprint=signature,
                    privileged_dim=model.privileged_dim,**extra),tmp)
    tmp.replace(path)


def load_model(path):
    state=torch.load(path,map_location='cpu',weights_only=False)
    model=Policy(state['state_dict']['map_grid'][0].numpy(),state['privileged_dim'],state['config']['hidden'],state['config']['components'])
    model.load_state_dict(state['state_dict']);model.eval()
    return model,state


def optimize(model,optimizer,c,roll,bootstrap):
    adv,returns=advantages(roll['reward'],roll['value'],roll['done'],bootstrap,c['gamma'],c['gae_lambda'])
    adv=(adv-adv.mean())/(adv.std()+1e-8)
    t,b=adv.shape;length=c['sequence']
    chunks=[(i,j) for i in range(0,t,length) for j in range(b)]
    metrics=[]
    for epoch in range(c['ppo_epochs']):
        random.shuffle(chunks)
        for offset in range(0,len(chunks),b):
            items=chunks[offset:offset+b]
            def take(key):return torch.from_numpy(np.stack([roll[key][i:i+length,j] for i,j in items],1))
            h=torch.from_numpy(np.stack([roll['hidden'][i,j] for i,j in items]))
            dist,value,_=model(take('obs'),h,take('privileged'),take('start'))
            lp=dist.log_prob(take('latent'));old=take('logp')
            a=torch.from_numpy(np.stack([adv[i:i+length,j] for i,j in items],1))
            target=torch.from_numpy(np.stack([returns[i:i+length,j] for i,j in items],1))
            logratio=lp-old;ratio=logratio.exp()
            policy=-torch.minimum(ratio*a,ratio.clamp(1-c['clip'],1+c['clip'])*a).mean()
            critic=.5*(value-target).square().mean()
            entropy=dist.exploration_bonus().mean()
            loss=policy+critic-c['entropy_coefficient']*entropy
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite PPO loss')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            with torch.no_grad():
                kl=((ratio-1)-logratio).mean().item()
                metrics.append([policy.item(),critic.item(),entropy.item(),kl,((ratio-1).abs()>c['clip']).float().mean().item()])
        if np.mean([m[3] for m in metrics[-len(chunks)//b:]])>.03:break
    result=dict(zip(('policy_loss','value_loss','exploration_bound','approx_kl','clip_fraction'),np.mean(metrics,0).tolist()))
    var=np.var(returns)
    result['explained_variance']=float(1-np.var(returns-roll['value'])/var) if var>1e-10 else 0.
    return result


def run(c,out,signature,log,resume):
    import sys
    sys.path.insert(0,c['app'])
    from rmuc_arena.engine import arena_map
    guard=MapGuard(arena_map('rmuc2027'))
    model=Policy(guard.raster(),53,c['hidden'],c['components'])
    log(dict(stage='init',parameters=sum(p.numel() for p in model.parameters()),actor_input=334,
             hidden=c['hidden'],workers=c['workers'],total_steps=c['total_steps'],fingerprint=signature))
    warm=out/'warm.pt';last=out/'last.pt'
    if warm.exists():
        if not resume:raise ValueError('existing run requires --resume or a new output directory')
        model,state=load_model(warm)
        if state['fingerprint']!=signature:raise ValueError('warm checkpoint fingerprint mismatch')
    else:
        receipt=pretrain(model,c,guard,out,log)
        write(out/'warm_receipt.json',receipt)
        save(warm,model,c,signature,steps=0,stage='warm')
    start_update=0;counts=None
    # BC drives variance toward demonstration noise. Restore exploration in
    # continuous space; the component means are never clamped to teacher points.
    with torch.no_grad():
        model.actor.weight[model.components*3:].zero_()
        model.actor.bias[model.components*3:]=c['initial_exploration_logstd']
    optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],eps=1e-5)
    if last.exists():
        if not resume:raise ValueError('existing checkpoint requires --resume')
        model,state=load_model(last)
        if state['fingerprint']!=signature:raise ValueError('PPO checkpoint fingerprint mismatch')
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'],eps=1e-5)
        optimizer.load_state_dict(state['optimizer']);start_update=state['update'];counts=state['episode_counts']
        torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        log(dict(stage='resume',steps=state['steps'],note='unfinished worlds reset; completed PPO updates retained'))
    updates=math.ceil(c['total_steps']/(c['workers']*c['rollout']))
    if start_update>=updates:return last
    vector=Parallel(c,counts);rows=vector.initial
    h=torch.zeros(c['workers'],model.hidden);starts=np.ones(c['workers'],np.float32)
    counts=counts or [0]*c['workers'];run_start=time.monotonic();episode_total=0
    try:
        for update in range(start_update,updates):
            storage={k:[] for k in ('obs','privileged','hidden','start','latent','logp','value','reward','done')}
            ep=[];rollout_wall=time.monotonic()
            model.eval()
            for t in range(c['rollout']):
                obs=stack(rows,'obs');priv=stack(rows,'privileged')
                before_h=h.numpy().copy()
                with torch.no_grad():
                    dist,val,h=model(torch.from_numpy(obs)[None],h,torch.from_numpy(priv)[None],torch.from_numpy(starts)[None])
                    latent=dist.sample()[0];lp=dist.log_prob(latent[None])[0]
                values=dict(obs=obs,privileged=priv,hidden=before_h,start=starts.copy(),latent=latent.numpy(),logp=lp.numpy(),value=val[0].numpy())
                rows=vector.step(coordinates(values['latent']))
                values.update(reward=np.array([r['reward'] for r in rows],np.float32),done=np.array([r['done'] for r in rows],np.float32))
                for key,value in values.items():storage[key].append(value)
                starts=values['done']
                counts=[r['episode_count'] for r in rows]
                for row in rows:
                    if 'episode' in row:
                        ep.append(row['episode']);episode_total+=1
                        with (out/'episodes.jsonl').open('a') as f:f.write(json.dumps(row['episode'],allow_nan=False)+'\n')
                if (t+1)%32==0:
                    log(dict(stage='rollout',update=update+1,step=t+1,steps=(update*c['rollout']+t+1)*c['workers'],completed_episodes=episode_total))
            rollout_s=time.monotonic()-rollout_wall
            with torch.no_grad():
                _,v,_=model(torch.from_numpy(stack(rows,'obs'))[None],h,torch.from_numpy(stack(rows,'privileged'))[None],torch.from_numpy(starts)[None])
            roll={k:np.stack(v) for k,v in storage.items()}
            model.train();learn_start=time.monotonic()
            metrics=optimize(model,optimizer,c,roll,v[0].numpy())
            metrics.update(stage='ppo',update=update+1,steps=(update+1)*c['workers']*c['rollout'],
                           rollout_s=rollout_s,optimization_s=time.monotonic()-learn_start,
                           decisions_per_s=c['workers']*c['rollout']/rollout_s,
                           completed_episodes=episode_total,elapsed_s=time.monotonic()-run_start)
            if ep:
                metrics['episode_mean']={k:float(np.mean([e[k] for e in ep])) for k in ('damage_dealt','deaths','return_total','enemy_control_fraction','outside_old_points_fraction','invalid_fraction')}
            log(metrics)
            save(last,model,c,signature,steps=metrics['steps'],stage='ppo',update=update+1,
                 optimizer=optimizer.state_dict(),episode_counts=counts,torch_rng=torch.get_rng_state(),
                 numpy_rng=np.random.get_state(),python_rng=random.getstate())
            if (update+1)%16==0 or update+1==updates:
                save(out/f'checkpoint-{metrics["steps"]}.pt',model,c,signature,steps=metrics['steps'],stage='ppo',update=update+1)
            if (out/'PAUSE').exists():raise PauseRequested('checkpoint saved; resume with --resume')
    finally:vector.close()
    return last


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--resume',action='store_true')
    p.add_argument('--smoke',action='store_true');p.add_argument('--no-eval',action='store_true')
    p.add_argument('--output');args=p.parse_args()
    c=config(args.config)
    if args.smoke:
        c.update(output=c['output']+'_smoke',duration=10,workers=2,warm_steps=2,warm_batch=2,
                 rollout=16,sequence=8,total_steps=64,ppo_epochs=1,eval_seeds=1,warm_eval_seeds=0)
    if args.output:c['output']=args.output
    out=Path(c['output']);out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(c['torch_threads']);torch.manual_seed(c['seed']);np.random.seed(c['seed']);random.seed(c['seed'])
    signature=fingerprint(c)
    lock=out/'RUNNING'
    lock_handle=(out/'run.lock').open('a+')
    try:fcntl.flock(lock_handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('another trainer holds this run directory')
    if args.resume:(out/'PAUSE').unlink(missing_ok=True)
    lock.write_text(str(os.getpid())+'\n')
    write(out/'resolved_config.json',c)
    def log(row):
        row['wall_time']=time.time()
        with (out/'train.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        write(out/'progress.json',row)
        print(json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
    try:
        checkpoint=run(c,out,signature,log,args.resume)
        if not args.no_eval:
            from .evaluate import evaluate,summarize
            log(dict(stage='evaluation',status='running'))
            if c['warm_eval_seeds']:
                evaluate(out/'warm.pt',out/'evaluation_warm',c['warm_eval_seeds'],c['workers'],log)
            evaluate(checkpoint,out/'evaluation_final',c['eval_seeds'],c['workers'],log)
            write(out/'analysis.json',summarize(out))
        log(dict(stage='complete',status='complete',checkpoint=str(checkpoint)))
    except PauseRequested as exc:
        log(dict(stage='paused',status='paused',reason=str(exc)))
    except BaseException as exc:
        log(dict(stage='failed',status='failed',error=repr(exc)));raise
    finally:
        lock.unlink(missing_ok=True);lock_handle.close()


if __name__=='__main__':main()
