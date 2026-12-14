"""GPU BC and recurrent PPO; physics/inference workers run independently on CPU."""
import json
from pathlib import Path
import random
import time
import copy
import numpy as np
import torch
from torch.nn import functional as F
from rm_rl.continuous_scratch.model import decode,decode_tensor
from rm_rl.continuous_scratch.train import advantages
from rm_rl.continuous_scratch.boundary import legality_cost
from rm_rl.specialist7.boundary import DestinationGuard
from rm_rl.continuous_tasks.common import write,digest
from .common import verify
from .model import load,save,migrate
from .task import OBS_DIM
from .evaluate import evaluate,jobs,quality
from rm_rl.recovery_bootstrap.training import load_data


def tensor(value):return torch.as_tensor(value,device='cuda')


def require_gpu():
    if not torch.cuda.is_available():raise RuntimeError('CUDA required; CPU fallback disabled')
    torch.set_num_threads(1)


def imitation(model,episodes,c):
    model.train()
    length=max(len(e['obs']) for e in episodes);batch=len(episodes)
    obs=np.zeros((length,batch,OBS_DIM),np.float32);start=np.zeros((length,batch),np.float32)
    target=np.zeros((length,batch,2),np.float32);latent=target.copy();weight=np.zeros((length,batch),np.float32)
    for j,e in enumerate(episodes):
        n=len(e['obs']);obs[:n,j]=e['obs'];start[:n,j]=e['start'];target[:n,j]=e['goal'];latent[:n,j]=e['latent'];weight[:n,j]=e['weight']/max(1.,e['weight'].sum())
    obs=tensor(obs);weight=tensor(weight)
    dist,_,_=model(obs,torch.zeros(batch,c['hidden'],device='cuda'),starts=tensor(start))
    coords=decode_tensor(dist.mean,obs)
    location=.5*(dist.mean-tensor(latent)).square().mean(-1)+F.smooth_l1_loss(coords,tensor(target),reduction='none').mean(-1)
    deviation=.05*(dist.normal.scale.log()-c['bc_logstd']).square().mean(-1)
    return ((location+deviation)*weight).sum()/batch,dict(goal_mae_m=float(((coords-tensor(target)).abs().mean(-1)*weight).sum().detach()/batch))


def rng():return dict(python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())


def restore_rng(state):
    random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'].cpu())
    torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda_rng']])


def validation_due(c,steps,validated):
    return steps>0 and steps>validated and (steps%c['validate_every']==0 or steps>=c['ppo_steps'])


def bc(c,data,out,signature,teacher,log):
    require_gpu();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    random.seed(20261116);np.random.seed(20261116);torch.manual_seed(20261116)
    try:model,_=load(c['initial_checkpoint'])
    except ValueError:model,_=migrate(c['initial_checkpoint'])
    model.cuda();optimizer=torch.optim.Adam(model.parameters(),lr=c['bc_learning_rate'])
    completed=updates=0
    if (out/'last.pt').exists():
        model,state=load(out/'last.pt','cuda')
        if state['fingerprint']!=signature:raise ValueError('Changed BC cannot resume')
        optimizer=torch.optim.Adam(model.parameters(),lr=c['bc_learning_rate']);optimizer.load_state_dict(state['optimizer'])
        completed=state['epoch'];updates=state['supervised_updates'];restore_rng(state)
    else:save(out/'initial.pt',model,c,signature,steps=0,stage='bc_initial',source=c['initial_checkpoint'])
    pending=[completed] if completed and (completed%10==0 or completed==c['bc_epochs']) else []
    for epoch in pending+list(range(completed+1,c['bc_epochs']+1)):
        verify(c)
        if epoch>completed:
            order=list(range(len(data)));random.shuffle(order);losses=[]
            for i in range(0,len(order),c['bc_batch_episodes']):
                loss,metrics=imitation(model,[data[j] for j in order[i:i+c['bc_batch_episodes']]],c)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite BC loss')
                optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step();updates+=1;losses.append(float(loss.detach()))
            save(out/'last.pt',model,c,signature,steps=0,epoch=epoch,supervised_updates=updates,optimizer=optimizer.state_dict(),stage='bc',**rng())
            log(status='bc_training',epoch=epoch,epochs=c['bc_epochs'],updates=updates,device='cuda',loss=float(np.mean(losses)),**metrics)
        if epoch%10==0 or epoch==c['bc_epochs']:
            snapshot=out/f'epoch-{epoch}.pt';save(snapshot,model,c,signature,steps=0,epoch=epoch,stage='bc')
            report=evaluate(c,jobs(c),out/'checks'/str(epoch),str(snapshot),log);decision=quality(report,teacher)
            write(out/'checks'/str(epoch)/'gate.json',decision)
            if decision['passed']:
                save(out/'best.pt',model,c,signature,steps=0,epoch=epoch,stage='bc',gate=decision)
                result=dict(qualified=True,checkpoint=str(out/'best.pt'),epoch=epoch,updates=updates,gate=decision)
                write(out/'complete.json',result);return result
    result=dict(qualified=False,checkpoint=None,epoch=c['bc_epochs'],updates=updates,reason='BC functional gate failed')
    write(out/'complete.json',result);return result


def optimize(model,optimizer,c,roll,bootstrap,guard,data,critic_only):
    # Checkpoint loaders deliberately return eval models for deployment. cuDNN
    # needs the recurrent forward in training mode to retain its backward reserve.
    model.train()
    adv,returns=advantages(roll['reward'],roll['value'],roll['done'],bootstrap,c['gamma'],c['gae_lambda'])
    active=roll['active']>.5;values=adv[active];adv=(adv-(values.mean() if len(values) else 0))/(values.std()+1e-8 if len(values) else 1.)
    chunks=[(i,j) for i in range(0,len(adv),c['sequence']) for j in range(c['workers'])];metrics=[]
    for _ in range(c['ppo_epochs']):
        random.shuffle(chunks);kls=[]
        for offset in range(0,len(chunks),c['workers']):
            losses=[];rows=[]
            for i,j in chunks[offset:offset+c['workers']]:
                start=max(0,i-c['burn_in']);hidden=tensor(roll['hidden'][start,j:j+1])
                if start<i:
                    with torch.no_grad():_,_,hidden=model(tensor(roll['obs'][start:i,j:j+1]),hidden,starts=tensor(roll['start'][start:i,j:j+1]))
                end=min(len(adv),i+c['sequence']);take=lambda k:tensor(roll[k][i:end,j:j+1])
                obs=take('obs');mask=take('active');denominator=mask.sum().clamp_min(1.)
                dist,value,_=model(obs,hidden,take('privileged'),take('start'))
                logratio=dist.log_prob(take('latent'))-take('logp');ratio=logratio.exp();a=tensor(adv[i:end,j:j+1])
                policy=-(torch.minimum(ratio*a,ratio.clamp(1-c['clip'],1+c['clip'])*a)*mask).sum()/denominator
                critic=.5*(value-tensor(returns[i:end,j:j+1])).square().mean()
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



def collect_rollout(c,pool,rows,shadow,hidden,decisions):
    roll={k:[] for k in ('obs','privileged','hidden','start','latent','logp','value','reward','done','active')};episodes=[]
    for _ in range(decisions//c['workers']):
        obs=np.stack([r['obs'] for r in rows]);priv=np.stack([r['privileged'] for r in rows]);starts=np.array([r['rnn_reset'] for r in rows],np.float32)
        with torch.no_grad():
            dist,value,nh=shadow(torch.from_numpy(obs)[None],hidden,torch.from_numpy(priv)[None],torch.from_numpy(starts)[None])
            latent=dist.sample()[0];lp=dist.log_prob(latent[None])[0]
        following=pool.step(decode(latent.numpy(),obs));rewards=np.array([r['reward'] for r in following],np.float32)
        for j,r in enumerate(following):
            if r['truncated']:
                with torch.no_grad():
                    _,tv,_=shadow(torch.from_numpy(r['terminal_obs'])[None,None],nh[j:j+1],torch.from_numpy(r['terminal_privileged'])[None,None],torch.tensor([[float(r['terminal_reset'])]]))
                rewards[j]+=c['gamma']*float(tv)
            if 'episode' in r:episodes.append(r['episode'])
        fields=dict(obs=obs,privileged=priv,hidden=hidden.numpy(),start=starts,latent=latent.numpy(),logp=lp.numpy(),value=value[0].numpy(),reward=rewards,
            done=np.array([r['done'] for r in following],np.float32),active=np.array([r['action_active'] for r in following],np.float32))
        for k,v in fields.items():roll[k].append(v)
        hidden=nh.detach();rows=following
    with torch.no_grad():
        _,bootstrap,_=shadow(torch.from_numpy(np.stack([r['obs'] for r in rows]))[None],hidden,
            torch.from_numpy(np.stack([r['privileged'] for r in rows]))[None],torch.tensor([[float(r['rnn_reset']) for r in rows]]))
    return {k:np.stack(v) for k,v in roll.items()},bootstrap[0].numpy(),rows,hidden,episodes


def ppo(c,data,source,out,signature,teacher,log):
    from .parallel import Parallel
    from .env import make_env
    from .regression import retention
    require_gpu();out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    model,state=load(source,'cuda');optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
    source_report=state['gate']['report'];best=(source_report['successes'],-source_report['mean_duration_s'],-source_report['motion']['path_m'])
    selected=source;steps=updates=actor_updates=validated=stale=0;counts=None;pool=None
    if (out/'last.pt').exists():
        model,state=load(out/'last.pt','cuda')
        if state['fingerprint']!=signature:raise ValueError('Changed PPO cannot resume')
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);optimizer.load_state_dict(state['optimizer'])
        steps=state['steps'];updates=state['updates'];actor_updates=state['actor_updates'];counts=state['counts'];restore_rng(state)
    if (out/'selection.json').exists():
        selection=json.loads((out/'selection.json').read_text());selected=selection['checkpoint'];best=tuple(selection['rank']);validated=selection['validated_steps'];stale=selection['stale']
    env=make_env(c,c['kind'],'near' if c['kind']=='recovery' else 'retreat');guard=DestinationGuard(env.guard);env.close()
    reason='budget_complete'
    try:
        while True:
            verify(c)
            if validation_due(c,steps,validated):
                if pool is not None:pool.close();pool=None
                path=out/f'step-{steps}.pt';save(path,model,c,signature,steps=steps,actor_updates=actor_updates,stage='ppo')
                report=evaluate(c,jobs(c),out/'checks'/str(steps),str(path),log);decision=quality(report,teacher)
                decision['retention']=retention(c,str(path),out/'checks'/str(steps)/'retention',log)
                decision['passed']=decision['passed'] and decision['retention']['passed'];write(out/'checks'/str(steps)/'gate.json',decision)
                log(status='ppo_validation',steps=steps,passed=decision['passed'],successes=report['successes'],reasons=decision['reasons'])
                if not decision['passed']:reason='functional_or_retention_gate_failed';break
                rank=(report['successes'],-report['mean_duration_s'],-report['motion']['path_m'])
                # Success first; time/path only matter once functional success is retained.
                meaningful=(rank[0]>best[0] or report['mean_duration_s']<(-best[1])*(1-c['min_improvement'])
                    or report['motion']['path_m']<(-best[2])*(1-c['min_improvement']))
                if rank>best:best=rank;selected=str(path)
                stale=0 if meaningful else stale+1
                validated=steps;write(out/'selection.json',dict(checkpoint=selected,rank=list(best),validated_steps=steps,stale=stale))
                if stale>=2:reason='two_checks_without_progress';break
            if steps>=c['ppo_steps']:break
            if pool is None:
                pool=Parallel(c,counts);rows=pool.initial;hidden=torch.zeros(c['workers'],c['hidden'])
            shadow=copy.deepcopy(model).cpu().eval()
            count=min(c['rollout']*c['workers'],c['ppo_steps']-steps)
            roll,bootstrap,rows,hidden,episodes=collect_rollout(c,pool,rows,shadow,hidden,count)
            critic_only=steps<c.get('critic_warmup_steps',2048)
            metrics=optimize(model,optimizer,c,roll,bootstrap,guard,data,critic_only)
            steps+=count;updates+=1;actor_updates+=int(not critic_only);counts=[r['episode_count'] for r in rows]
            save(out/'last.pt',model,c,signature,steps=steps,updates=updates,actor_updates=actor_updates,counts=counts,
                optimizer=optimizer.state_dict(),source=source,stage='ppo',**rng())
            with (out/'episodes.jsonl').open('a') as f:
                for episode in episodes:f.write(json.dumps(episode,allow_nan=False)+'\n')
            log(status='ppo_training',steps=steps,budget=c['ppo_steps'],updates=updates,actor_updates=actor_updates,
                critic_only=critic_only,device='cuda',episodes=len(episodes),**metrics)
        result=dict(qualified=True,steps=steps,updates=updates,actor_updates=actor_updates,checkpoint=selected,
            used_bc_fallback=selected==source,stop_reason=reason)
        write(out/'complete.json',result);return result
    finally:
        if pool is not None:pool.close()
