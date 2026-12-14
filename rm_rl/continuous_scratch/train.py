"""Fresh recurrent PPO spatial curriculum. No teacher or demonstration loading."""
import argparse, fcntl, hashlib, json, os, random, time
from pathlib import Path
import numpy as np
import torch
from .model import Policy, decode, decode_tensor
from .boundary import legality_cost
from .env import Env
from .runtime import Parallel, stack, write, fingerprint


def advantages(reward,value,done,bootstrap,gamma,lam):
    adv=np.zeros_like(reward);tail=np.zeros_like(bootstrap)
    for t in reversed(range(len(reward))):
        following=bootstrap if t==len(reward)-1 else value[t+1]
        tail=reward[t]+gamma*(1-done[t])*following-value[t]+gamma*lam*(1-done[t])*tail
        adv[t]=tail
    return adv,adv+value


def save(path,model,c,signature,**extra):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(schema='scratch-v2',state_dict=model.state_dict(),config=c,fingerprint=signature,**extra),tmp)
    tmp.replace(path)


def load_model(path):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema')!='scratch-v2':raise ValueError('Only scratch-v2 checkpoints accepted')
    model=Policy(state['state_dict']['map_grid'][0].numpy(),53,state['config']['hidden'])
    model.load_state_dict(state['state_dict']);model.eval()
    return model,state

def optimize(model,optimizer,c,roll,bootstrap,guard=None):
    adv,returns=advantages(roll['reward'],roll['value'],roll['done'],bootstrap,c['gamma'],c['gae_lambda'])
    active=roll.get('active',np.ones_like(adv))>.5
    observed=adv[active]
    adv=(adv-(observed.mean() if len(observed) else 0))/(observed.std()+1e-8 if len(observed) else 1.)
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
            mask=take('active') if 'active' in roll else torch.ones_like(a)
            denominator=mask.sum().clamp_min(1.)
            policy=-(torch.minimum(ratio*a,ratio.clamp(1-c['clip'],1+c['clip'])*a)*mask).sum()/denominator
            critic=.5*(value-target).square().mean()
            entropy=(dist.exploration_bonus()*mask).sum()/denominator
            geometry=policy.new_zeros(())
            coefficient=c.get('legality_coefficient',0.)
            if coefficient:
                if guard is None:raise ValueError('Map geometry required for coordinate constraint')
                geometry=(legality_cost(decode_tensor(dist.mean,take('obs')),guard)*mask).sum()/denominator
            loss=policy+critic-c['entropy_coefficient']*entropy+coefficient*geometry
            if not torch.isfinite(loss):raise FloatingPointError('nonfinite PPO loss')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            with torch.no_grad():
                kl=(((ratio-1)-logratio)*mask).sum().item()/denominator.item()
                metrics.append([policy.item(),critic.item(),entropy.item(),kl,((ratio-1).abs()>c['clip']).float().mean().item(),geometry.item()])
        if np.mean([m[3] for m in metrics[-len(chunks)//b:]])>.03:break
    result=dict(zip(('policy_loss','value_loss','coordinate_entropy','approx_kl','clip_fraction','geometry_penalty'),np.mean(metrics,0).tolist()))
    var=np.var(returns)
    result['explained_variance']=float(1-np.var(returns-roll['value'])/var) if var>1e-10 else 0.
    return result


def run(c,out,signature,log,resume):
    env=Env(c);guard=env.geometry;model=Policy(guard.raster(),53,c['hidden']);env.close()
    optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
    steps=0;stage_index=0;passes=0;counts=None
    if resume:
        model,state=load_model(out/'last.pt')
        if state['fingerprint']!=signature:raise ValueError('Configuration/code changed since checkpoint')
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);optimizer.load_state_dict(state['optimizer'])
        steps=state['steps'];stage_index=state['stage_index'];passes=state['passes'];counts=state['counts']
        torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
    else:
        if (out/'last.pt').exists() or (out/'initial.pt').exists():raise ValueError('Existing run: use --resume or new output')
        source=c.get('initialization',{}).get('source_checkpoint')
        if source:
            model,previous=load_model(source)
            checksum=hashlib.sha256(Path(source).read_bytes()).hexdigest()
            if checksum!=c['initialization']['source_sha256']:raise ValueError('Source checkpoint changed')
            optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
            if c.get('inherit_curriculum_progress'):
                if previous['config']['curriculum']!=c['curriculum']:
                    raise ValueError('Cannot inherit progress across different curricula')
                stage_index=previous['stage_index'];passes=previous['passes'];counts=previous['counts']
            write(out/'initialization_receipt.json',dict(source=str(Path(source).resolve()),sha256=checksum,
                  source_steps=previous['steps'],weights='own scratch-v2 continuation; fresh optimizer',
                  inherited_stage_index=stage_index,inherited_passes=passes,inherited_counts=counts))
        save(out/'initial.pt',model,c,signature,steps=0)
    stage=c['curriculum'][stage_index]
    log(dict(status='starting',steps=steps,curriculum_stage=stage,parameters=sum(p.numel() for p in model.parameters()),initialization=c['initialization']['weights'],source_steps=c.get('source_steps',0)))
    pool=Parallel(c,stage,counts)
    rows=pool.initial;b=c['workers'];h=torch.zeros(b,c['hidden']);starts=np.ones(b,np.float32)
    counts=[(counts[i] if counts else 0)+1 for i in range(b)]
    next_validation=(steps//c['validate_every']+1)*c['validate_every']
    try:
        while steps<c['total_steps']:
            if (out/'PAUSE').exists():log(dict(status='paused',steps=steps,curriculum_stage=stage));break
            roll={k:[] for k in ['obs','privileged','hidden','start','latent','logp','value','reward','done','active']}
            episodes=[];start_time=time.monotonic()
            for t in range(c['rollout']):
                obs=stack(rows,'obs');priv=stack(rows,'privileged')
                with torch.no_grad():
                    dist,value,nh=model(torch.from_numpy(obs)[None],h,torch.from_numpy(priv)[None],torch.from_numpy(starts)[None])
                    latent=dist.sample()[0];lp=dist.log_prob(latent[None])[0]
                following=pool.step(decode(latent.numpy(),obs))
                reward=np.array([r['reward'] for r in following],np.float32)
                # Bootstrap the actual final observation, never the reset world.
                for j,r in enumerate(following):
                    if r['truncated']:
                        with torch.no_grad():
                            _,terminal_v,_=model(torch.from_numpy(r['terminal_obs'])[None,None],nh[j:j+1],torch.from_numpy(r['terminal_privileged'])[None,None])
                        reward[j]+=c['gamma']*terminal_v.item()
                    if 'episode' in r:
                        episodes.append(r['episode'])
                        with (out/'episodes.jsonl').open('a') as f:f.write(json.dumps(r['episode'])+'\n')
                done=np.array([r['done'] for r in following],np.float32)
                active=np.array([r['decision_active'] for r in following],np.float32)
                data=dict(obs=obs,privileged=priv,hidden=h.numpy(),start=starts,latent=latent.numpy(),logp=lp.numpy(),value=value[0].numpy(),reward=reward,done=done,active=active)
                for k,v in data.items():roll[k].append(v)
                h=nh.detach();rows=following;starts=done;steps+=b
                counts=[r['episode_count'] for r in rows]
            roll={k:np.stack(v) for k,v in roll.items()}
            with torch.no_grad():
                _,v,_=model(torch.from_numpy(stack(rows,'obs'))[None],h,torch.from_numpy(stack(rows,'privileged'))[None],torch.from_numpy(starts)[None])
            metrics=optimize(model,optimizer,c,roll,v[0].numpy(),guard)
            def checkpoint(path):
                save(path,model,c,signature,steps=steps,stage_index=stage_index,passes=passes,counts=counts,optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate())
            checkpoint(out/'last.pt')
            log(dict(status='training',steps=steps,total_steps=c['total_steps'],curriculum_stage=stage,episodes=len(episodes),mean_return=float(np.mean([r['return_total'] for r in episodes])) if episodes else None,
                boundary_means={k:float(np.mean([r.get(k,0) for r in episodes])) for k in ['raw_invalid_fraction','invalid_fraction','projected_fraction','effective_invalid_fraction']} if episodes else {},seconds=time.monotonic()-start_time,**metrics))
            if steps>=next_validation:
                from .validate import validate
                log(dict(status='curriculum_check',steps=steps,curriculum_stage=stage))
                snapshot=out/f'step-{steps}.pt';checkpoint(snapshot)
                report=validate(snapshot,c,stage,steps,out/'checks'/str(steps));passes=passes+1 if report['passed'] else 0
                log(dict(status='curriculum_check_complete',**report,consecutive_passes=passes))
                if passes>=2 and stage_index<len(c['curriculum'])-1:
                    stage_index+=1;stage=c['curriculum'][stage_index];passes=0;pool.set_stage(stage)
                    log(dict(status='curriculum_promoted',steps=steps,curriculum_stage=stage))
                checkpoint(out/'last.pt');next_validation+=c['validate_every']
        else:log(dict(status='budget_complete',steps=steps,curriculum_stage=stage,consecutive_passes=passes,qualification='Spatial curriculum only; not full-match qualification'))
    finally:pool.close()


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');p.add_argument('--output');a=p.parse_args()
    c=json.loads(Path(a.config).read_text())
    init=c['initialization']
    if init['weights'] not in ('random','own_scratch_checkpoint') or init.get('teacher_checkpoint') is not None or init.get('demonstration_dataset') is not None or init.get('anchor_initialization'):
        raise ValueError('Scratch initialization contract violated')
    if init['weights']=='own_scratch_checkpoint' and not all(init.get(k) for k in ('source_checkpoint','source_sha256')):
        raise ValueError('Continuation requires a source and exact checksum')
    if a.smoke:c.update(workers=2,total_steps=32,rollout=16,sequence=8,ppo_epochs=1,horizon_s=5,validate_every=32,validation_matches=2)
    out=Path(a.output or c['output']).resolve();out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(c['torch_threads']);random.seed(c['seed']);np.random.seed(c['seed']);torch.manual_seed(c['seed'])
    signature=fingerprint(c)
    if a.resume:(out/'PAUSE').unlink(missing_ok=True)
    write(out/'config.json',c);write(out/'RUNNING',dict(pid=os.getpid(),fingerprint=signature))
    def log(row):
        row=dict(time=time.time(),**row);write(out/'progress.json',row)
        line=json.dumps(row,ensure_ascii=False,allow_nan=False)
        with (out/'train.jsonl').open('a') as f:f.write(line+'\n')
        print(line,flush=True)
    try:run(c,out,signature,log,a.resume)
    except BaseException as exc:
        log(dict(status='error',error=repr(exc)));raise
    finally:(out/'RUNNING').unlink(missing_ok=True)

if __name__=='__main__':main()
