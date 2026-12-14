"""Bounded recurrent PPO branches; combat parameters are never overwritten."""
import json
from pathlib import Path
import random
import time
import numpy as np
import torch
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_scratch.train import load_model
from rm_rl.continuous_tasks.train import optimize
from rm_rl.continuous_tasks.common import write,setup
from .model import migrate,save,load
from .runtime import Parallel
from .evaluate import evaluate,passed,score


def stack(rows,key):return np.stack([r[key] for r in rows])


def branch(c,spec,root,signature,log,baselines,smoke=False,preflight_stop_after=None):
    out=Path(root)/spec['name'];out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed'])
    torch.set_num_threads(c['torch_threads']);setup(c)
    from rmuc_arena.engine import arena_map
    from rm_rl.continuous_scratch.geometry import Geometry
    arena=arena_map('rmuc2027');guard=Geometry(arena)
    stages=['chase'] if spec['kind']=='chase' else ['near','far','pressure']
    steps=0;updates=0;index=0;counts=None;stale=0;best=None;passed_stages=[]
    current_score=score(baselines[stages[0]],stages[0])
    if (out/'last.pt').exists():
        model,state=load(out/'last.pt')
        if state['fingerprint']!=signature:raise ValueError('Changed config/source; use a new run')
        steps=state['steps'];updates=state['updates'];index=state['stage_index'];counts=state['counts']
        stale=state['stale'];best=state['best'];current_score=state['current_score'];passed_stages=state['passed_stages']
        torch.set_rng_state(state['torch_rng']);np.random.set_state(state['numpy_rng']);random.setstate(state['python_rng'])
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);optimizer.load_state_dict(state['optimizer'])
    else:
        model=migrate(c['source'],arena);optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
        save(out/'initial.pt',model,c,signature,steps=0,source=c['source'])
    original,_=load_model(c['source']);original.requires_grad_(False)
    b=c['workers'];h=torch.zeros(b,c['hidden']);old_h=h.clone();pool=None;rows=None
    def checkpoint(path):
        save(path,model,c,signature,steps=steps,updates=updates,stage_index=index,counts=counts,
             stale=stale,best=best,current_score=current_score,passed_stages=passed_stages,
             optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=np.random.get_state(),python_rng=random.getstate(),
             source=c['source'],branch=spec)
    def event(**kwargs):
        row=dict(branch=spec['name'],steps=steps,budget=spec['steps'],stage=stages[index],time=time.time(),**kwargs)
        write(out/'progress.json',row)
        with (out/'train.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        log(**row)
    try:
        while steps<spec['steps']:
            if (Path(root)/'PAUSE').exists():
                checkpoint(out/'last.pt');event(status='paused');return dict(status='paused',steps=steps)
            if pool is None:
                pool=Parallel(c,stages[index],spec['offset'],counts);rows=pool.initial
                h=torch.zeros(b,c['hidden']);old_h=h.clone()
                counts=[(counts[i] if counts else 0)+1 for i in range(b)]
            started=time.monotonic();roll={k:[] for k in ('obs','privileged','hidden','start','latent','logp','value','reward','done','active')}
            episodes=[];length=min(c['rollout'],int(np.ceil((spec['steps']-steps)/b)))
            for _ in range(length):
                obs,priv=stack(rows,'obs'),stack(rows,'privileged')
                starts=np.array([r['rnn_reset'] for r in rows],np.float32)
                with torch.no_grad():
                    dist,value,nh=model(torch.from_numpy(obs)[None],h,torch.from_numpy(priv)[None],torch.from_numpy(starts)[None])
                    latent=dist.sample()[0];lp=dist.log_prob(latent[None])[0]
                    goals=decode(latent.numpy(),obs)
                    if spec['kind']!='chase':
                        old_dist,_,old_h=original(torch.from_numpy(obs)[None],old_h,starts=torch.from_numpy(starts)[None])
                        old_goals=decode(old_dist.mean[0].numpy(),obs)
                        goals=np.where(np.array([r['use_recovery'] for r in rows])[:,None],goals,old_goals)
                following=pool.step(goals)
                rewards=np.array([r['reward'] for r in following],np.float32)
                for j,r in enumerate(following):
                    if r['truncated']:
                        with torch.no_grad():
                            _,tv,_=model(torch.from_numpy(r['terminal_obs'])[None,None],nh[j:j+1],torch.from_numpy(r['terminal_privileged'])[None,None])
                        rewards[j]+=c['gamma']*tv.item()
                    if 'episode' in r:
                        episodes.append(r['episode'])
                        with (out/'episodes.jsonl').open('a') as f:f.write(json.dumps(r['episode'],allow_nan=False)+'\n')
                done=np.array([r['done'] for r in following],np.float32)
                active=np.array([r['decision_active'] for r in following],np.float32)
                data=dict(obs=obs,privileged=priv,hidden=h.numpy(),start=starts,latent=latent.numpy(),logp=lp.numpy(),value=value[0].numpy(),reward=rewards,done=done,active=active)
                for k,v in data.items():roll[k].append(v)
                h=nh.detach();rows=following;steps+=b;counts=[r['episode_count'] for r in rows]
            roll={k:np.stack(v) for k,v in roll.items()}
            with torch.no_grad():
                _,v,_=model(torch.from_numpy(stack(rows,'obs'))[None],h,torch.from_numpy(stack(rows,'privileged'))[None],
                            torch.tensor([[float(r['rnn_reset']) for r in rows]]))
            metrics=optimize(model,optimizer,c,roll,v[0].numpy(),guard,critic_only=updates<2)
            updates+=1;checkpoint(out/'last.pt')
            event(status='training',updates=updates,critic_only=updates<=2,active_decisions=int(roll['active'].sum()),
                  episodes=len(episodes),recovered_episodes=sum(e.get('recovered',False) for e in episodes),
                  seconds=time.monotonic()-started,**metrics)
            if steps%c['validate_every']==0 or steps>=spec['steps']:
                pool.close();pool=None;stage=stages[index]
                snapshot=out/f'step-{steps}.pt';checkpoint(snapshot)
                event(status='validating')
                report=evaluate(c,stage,str(snapshot),'chase_candidate' if spec['kind']=='chase' else 'composite',
                                out/'checks'/str(steps)/stage,signature,small=smoke)
                good=passed(report,stage,c,baselines.get(stage))
                prior={}
                for previous in stages[:index]:
                    prior[previous]=evaluate(c,previous,str(snapshot),'composite',out/'checks'/str(steps)/previous,signature,small=smoke)
                    good=good and passed(prior[previous],previous,c)
                value=score(report,stage)
                if value>current_score+c['min_improvement']:current_score=value;stale=0
                else:stale+=1
                rank=(index,value)
                if best is None or rank>tuple(best['rank']):
                    best=dict(rank=list(rank),steps=steps,stage=stage,passed=bool(good),report=report,prior=prior)
                    checkpoint(out/'best.pt')
                event(status='validation_complete',report=report,prior=prior,passed=bool(good),stale=stale)
                if good and stage not in passed_stages:passed_stages.append(stage)
                if good and index<len(stages)-1:
                    index+=1;stale=0;current_score=score(baselines[stages[index]],stages[index]);event(status='curriculum_promoted')
                checkpoint(out/'last.pt')
                if preflight_stop_after is not None and steps>=preflight_stop_after and steps<spec['steps']:
                    event(status='preflight_yield');return dict(status='preflight_yield',steps=steps)
                if stale>=c['patience']:
                    event(status='early_stop',reason='Two development checks without improvement');break
        result=dict(status='complete',branch=spec,steps=steps,passed_stages=passed_stages,best=best,
                    checkpoint=str(out/'best.pt') if best else None,qualification='skill experiment; no deployment approval')
        write(out/'complete.json',result);return result
    finally:
        if pool is not None:pool.close()
