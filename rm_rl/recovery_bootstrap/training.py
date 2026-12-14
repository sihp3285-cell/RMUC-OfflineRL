"""BC followed by one bounded recurrent PPO pilot with demonstration replay."""
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from torch.nn import functional as F
from rm_rl.continuous_recovery.model import load,save
from rm_rl.continuous_scratch.model import decode,decode_tensor
from rm_rl.continuous_scratch.train import advantages
from rm_rl.continuous_scratch.boundary import legality_cost
from rm_rl.specialist7.boundary import DestinationGuard
from rm_rl.continuous_tasks.common import write,digest
from .common import verify
from .evaluate import evaluate,recovery_jobs


def load_data(rows):
    data=[]
    for row in rows:
        if digest(row['data_file'])!=row['data_sha256']:raise ValueError('Training data hash changed')
        with np.load(row['data_file']) as f:data.append({k:f[k].copy() for k in f.files})
    return data


def imitation(model,episodes,c):
    length=max(len(e['obs']) for e in episodes);batch=len(episodes)
    obs=np.zeros((length,batch,334),np.float32);start=np.zeros((length,batch),np.float32)
    target=np.zeros((length,batch,2),np.float32);latent=target.copy();weight=np.zeros((length,batch),np.float32)
    for j,e in enumerate(episodes):
        n=len(e['obs']);obs[:n,j]=e['obs'];start[:n,j]=e['start'];target[:n,j]=e['goal'];latent[:n,j]=e['latent'];weight[:n,j]=e['weight']/max(1.,e['weight'].sum())
    obs=torch.from_numpy(obs);weight=torch.from_numpy(weight)
    dist,_,_=model(obs,torch.zeros(batch,c['hidden']),starts=torch.from_numpy(start))
    coordinate=F.smooth_l1_loss(decode_tensor(dist.mean,obs),torch.from_numpy(target),reduction='none').mean(-1)
    location=.5*(dist.mean-torch.from_numpy(latent)).square().mean(-1)+coordinate
    deviation=.05*(dist.normal.scale.log()-c['bc_logstd']).square().mean(-1)
    return ((location+deviation)*weight).sum()/batch,dict(goal_mae_m=float(((decode_tensor(dist.mean,obs)-torch.from_numpy(target)).abs().mean(-1)*weight).sum().detach()/batch))


def quality(report,teacher):
    courses=report['courses'];reasons=[]
    for course,m in courses.items():
        if m['recovery_rate']<.9:reasons.append(course+' recovery below90%')
    if report['deaths'] or report['effective_invalid']>0:reasons.append('Deaths or invalid effective endpoints')
    if report['mean_duration_s']>2*teacher['mean_duration_s']:reasons.append('Recovery time exceeds2x positive control')
    if report['motion']['path_m']>2*teacher['motion']['path_m']:reasons.append('Path exceeds2x positive control')
    if report['motion']['stuck_decisions']>teacher['motion']['stuck_decisions']+20:reasons.append('Excessive off-goal stagnation')
    if report['motion']['reversals']>1.5*teacher['motion']['reversals']+8:reasons.append('Excessive actual movement reversals')
    return dict(passed=not reasons,reasons=reasons,report=report)


def bc(c,data,out,signature,teacher,log):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    parent_log=log
    def log(**fields):write(out/'progress.json',fields);parent_log(**fields)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    random.seed(20261116);np.random.seed(20261116);torch.manual_seed(20261116);torch.set_num_threads(1)
    updates=completed_epoch=0
    if (out/'last.pt').exists():
        model,state=load(out/'last.pt')
        if state['fingerprint']!=signature:raise ValueError('Changed BC run cannot resume')
        completed_epoch=state['epoch'];updates=state['supervised_updates'];random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        optimizer=torch.optim.Adam(model.parameters(),lr=c['bc_learning_rate']);optimizer.load_state_dict(state['optimizer'])
    else:
        model,_=load(c['chase']);optimizer=torch.optim.Adam(model.parameters(),lr=c['bc_learning_rate'])
        save(out/'initial.pt',model,c,signature,steps=0,source=c['chase'],stage='bc_initial',independent_expert=True)
    for epoch in range(max(1,completed_epoch),c['bc_epochs']+1):
        verify(c);losses=[]
        if epoch>completed_epoch:
            order=list(range(len(data)));random.shuffle(order)
            for i in range(0,len(order),c['bc_batch_episodes']):
                batch=[data[j] for j in order[i:i+c['bc_batch_episodes']]];loss,metrics=imitation(model,batch,c)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite imitation loss')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();updates+=1;losses.append(float(loss.detach()))
            save(out/'last.pt',model,c,signature,steps=0,epoch=epoch,supervised_updates=updates,source=c['chase'],stage='bc',optimizer=optimizer.state_dict(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state())
            log(status='bc_training',epoch=epoch,epochs=c['bc_epochs'],updates=updates,loss=float(np.mean(losses)),**metrics)
        if epoch%10==0 or epoch==c['bc_epochs']:
            snapshot=out/f'epoch-{epoch}.pt'
            if not snapshot.exists():save(snapshot,model,c,signature,steps=0,epoch=epoch,supervised_updates=updates,source=c['chase'],stage='bc')
            report=evaluate(c,recovery_jobs(c),out/'checks'/str(epoch),str(snapshot),log)
            decision=quality(report,teacher);write(out/'checks'/str(epoch)/'gate.json',decision)
            log(status='bc_validation',epoch=epoch,passed=decision['passed'],recovered=report['recovered'],n=report['n'],reasons=decision['reasons'])
            if decision['passed']:
                save(out/'best.pt',model,c,signature,steps=0,epoch=epoch,supervised_updates=updates,source=c['chase'],stage='bc',gate=decision)
                result=dict(qualified=True,checkpoint=str(out/'best.pt'),epoch=epoch,updates=updates,gate=decision);write(out/'complete.json',result);return result
    result=dict(qualified=False,checkpoint=None,epoch=c['bc_epochs'],updates=updates,reason='BC did not pass deterministic recovery and trajectory gates')
    write(out/'complete.json',result);return result


def optimize(model,optimizer,c,roll,bootstrap,guard,data,critic_only):
    adv,returns=advantages(roll['reward'],roll['value'],roll['done'],bootstrap,c['gamma'],c['gae_lambda'])
    active=roll['active']>.5;values=adv[active];adv=(adv-values.mean())/(values.std()+1e-8)
    chunks=[(i,j) for i in range(0,len(adv),c['sequence']) for j in range(c['workers'])];metrics=[]
    for _ in range(c['ppo_epochs']):
        random.shuffle(chunks);kls=[]
        for offset in range(0,len(chunks),c['workers']):
            losses=[];rows=[]
            for i,j in chunks[offset:offset+c['workers']]:
                start=max(0,i-c['burn_in']);hidden=torch.from_numpy(roll['hidden'][start,j:j+1])
                if start<i:
                    with torch.no_grad():_,_,hidden=model(torch.from_numpy(roll['obs'][start:i,j:j+1]),hidden,starts=torch.from_numpy(roll['start'][start:i,j:j+1]))
                end=min(len(adv),i+c['sequence']);take=lambda k:torch.from_numpy(roll[k][i:end,j:j+1])
                obs=take('obs');mask=take('active');denominator=mask.sum().clamp_min(1.)
                dist,value,_=model(obs,hidden,take('privileged'),take('start'))
                logratio=dist.log_prob(take('latent'))-take('logp');ratio=logratio.exp();a=torch.from_numpy(adv[i:end,j:j+1])
                policy=-(torch.minimum(ratio*a,ratio.clamp(1-c['clip'],1+c['clip'])*a)*mask).sum()/denominator
                critic=.5*(value-torch.from_numpy(returns[i:end,j:j+1])).square().mean()
                entropy=(dist.exploration_bonus()*mask).sum()/denominator
                geometry=(legality_cost(decode_tensor(dist.mean,obs),guard)*mask).sum()/denominator
                losses.append(critic if critic_only else critic+policy-c['entropy_coefficient']*entropy+c['legality_coefficient']*geometry)
                kl=float((((ratio-1)-logratio)*mask).sum().detach()/denominator);kls.append(kl)
                rows.append((float(policy.detach()),float(critic.detach()),kl))
            loss=torch.stack(losses).mean();anchor=loss.new_zeros(())
            if not critic_only:
                anchor,_=imitation(model,random.sample(data,min(2,len(data))),c);loss=loss+c['imitation_coefficient']*anchor
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite pilot PPO')
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),.5);optimizer.step()
            metrics.extend([(*r,float(anchor.detach())) for r in rows])
        if not critic_only and np.mean(kls)>c['target_kl']:break
    result=dict(zip(('policy_loss','value_loss','approx_kl','imitation_loss'),np.mean(metrics,0).tolist()))
    result['explained_variance']=float(1-np.var(returns-roll['value'])/max(1e-8,np.var(returns)))
    return result


def ppo(c,data,source,out,signature,teacher,log):
    from .parallel import Parallel
    from .env import RecoveryEnv
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    parent_log=log
    def log(**fields):write(out/'progress.json',fields);parent_log(**fields)
    random.seed(20261117);np.random.seed(20261117);torch.manual_seed(20261117);torch.set_num_threads(1)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    model,source_state=load(source);optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
    env=RecoveryEnv(c);guard=DestinationGuard(env.guard);env.close()
    source_report=source_state['gate']['report'];best=(source_report['recovered'],-source_report['mean_duration_s'],-source_report['motion']['path_m'])
    steps=updates=validated=0;counts=None;pool=None;selected=source
    if (out/'last.pt').exists():
        model,state=load(out/'last.pt')
        if state['fingerprint']!=signature:raise ValueError('Changed PPO run cannot resume')
        steps=state['steps'];updates=state['updates'];counts=state['counts'];random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);optimizer.load_state_dict(state['optimizer'])
    if (out/'selection.json').exists():
        selection=json.loads((out/'selection.json').read_text());selected=selection['checkpoint'];best=tuple(selection['rank']);validated=selection['validated_steps']
    try:
        while True:
            verify(c)
            if steps and steps%c['validate_every']==0 and steps>validated:
                if pool is not None:pool.close();pool=None
                path=out/f'step-{steps}.pt'
                if not path.exists():save(path,model,c,signature,steps=steps,source=source,stage='ppo')
                report=evaluate(c,recovery_jobs(c),out/'checks'/str(steps),str(path),log);decision=quality(report,teacher);write(out/'checks'/str(steps)/'gate.json',decision)
                log(status='ppo_validation',steps=steps,passed=decision['passed'],recovered=report['recovered'],reasons=decision['reasons'])
                if not decision['passed']:
                    log(status='ppo_stopped_at_gate',steps=steps,note='Retain qualified BC snapshot; no degraded PPO checkpoint selected');break
                rank=(report['recovered'],-report['mean_duration_s'],-report['motion']['path_m'])
                if rank>best:best=rank;selected=str(path)
                validated=steps;write(out/'selection.json',dict(checkpoint=selected,rank=list(best),validated_steps=steps))
            if steps>=c['ppo_steps']:break
            if pool is None:
                pool=Parallel(c,counts);rows=pool.initial;hidden=torch.zeros(c['workers'],c['hidden'])
            start=time.monotonic();roll={k:[] for k in ('obs','privileged','hidden','start','latent','logp','value','reward','done','active')};episodes=[]
            for _ in range(min(c['rollout'],(c['ppo_steps']-steps)//c['workers'])):
                obs=np.stack([r['obs'] for r in rows]);priv=np.stack([r['privileged'] for r in rows]);starts=np.array([r['rnn_reset'] for r in rows],np.float32)
                with torch.no_grad():dist,value,nh=model(torch.from_numpy(obs)[None],hidden,torch.from_numpy(priv)[None],torch.from_numpy(starts)[None]);latent=dist.sample()[0];lp=dist.log_prob(latent[None])[0]
                following=pool.step(decode(latent.numpy(),obs));rewards=np.array([r['reward'] for r in following],np.float32)
                for j,r in enumerate(following):
                    if r['truncated']:
                        with torch.no_grad():_,tv,_=model(torch.from_numpy(r['terminal_obs'])[None,None],nh[j:j+1],torch.from_numpy(r['terminal_privileged'])[None,None],torch.tensor([[float(r['terminal_reset'])]]))
                        rewards[j]+=c['gamma']*float(tv)
                    if 'episode' in r:episodes.append(r['episode'])
                sample=dict(obs=obs,privileged=priv,hidden=hidden.numpy(),start=starts,latent=latent.numpy(),logp=lp.numpy(),value=value[0].numpy(),reward=rewards,
                            done=np.array([r['done'] for r in following],np.float32),active=np.array([r['action_active'] for r in following],np.float32))
                for k,v in sample.items():roll[k].append(v)
                hidden=nh.detach();rows=following;steps+=c['workers'];counts=[r['episode_count'] for r in rows]
            roll={k:np.stack(v) for k,v in roll.items()}
            with torch.no_grad():_,bootstrap,_=model(torch.from_numpy(np.stack([r['obs'] for r in rows]))[None],hidden,torch.from_numpy(np.stack([r['privileged'] for r in rows]))[None],torch.tensor([[float(r['rnn_reset']) for r in rows]]))
            metrics=optimize(model,optimizer,c,roll,bootstrap[0].numpy(),guard,data,updates<2);updates+=1
            save(out/'last.pt',model,c,signature,steps=steps,updates=updates,counts=counts,optimizer=optimizer.state_dict(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),source=source,stage='ppo')
            with (out/'episodes.jsonl').open('a') as f:
                for episode in episodes:f.write(json.dumps(episode,allow_nan=False)+'\n')
            log(status='ppo_training',steps=steps,budget=c['ppo_steps'],updates=updates,critic_only=updates<=2,recovered=sum(e['recovered'] for e in episodes),episodes=len(episodes),seconds=time.monotonic()-start,**metrics)
        result=dict(steps=steps,updates=updates,checkpoint=selected,used_bc_fallback=selected==source);write(out/'complete.json',result);return result
    finally:
        if pool is not None:pool.close()
