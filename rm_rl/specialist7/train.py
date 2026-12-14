"""Independent expert PPO; only gate-passing checkpoints are selectable."""
import json
from pathlib import Path
import random
import time
import numpy as np
import torch

from .parallel import Parallel
from .boundary import DestinationGuard
from .evaluate import skill_evaluate,skill_pass
from .env import Env
from .runtime import verify_manifest
from rm_rl.continuous_recovery.model import load,save
from rm_rl.continuous_scratch.model import decode
from rm_rl.continuous_tasks.train import optimize
from rm_rl.continuous_tasks.common import write,digest


def branch(c,spec,out,signature,log,smoke=False,stop_after=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return json.loads((out/'complete.json').read_text())
    random.seed(spec['seed']);np.random.seed(spec['seed']);torch.manual_seed(spec['seed']);torch.set_num_threads(1)
    original_sha=digest(c['chase']);stages=['defense'] if spec['kind']=='defense' else ['near','far','pressure']
    steps=updates=index=stale=0;counts=None;best=None;passed_stages=[];best_progress=-float('inf')
    if (out/'last.pt').exists():
        model,state=load(out/'last.pt')
        if state['fingerprint']!=signature:raise ValueError('Cannot resume changed specialist sources/config')
        for key in ('steps','updates','index','stale','counts','best','passed_stages','best_progress'):
            if key not in state:raise ValueError('Incomplete resume state: '+key)
        steps=state['steps'];updates=state['updates'];index=state['index'];stale=state['stale'];counts=state['counts'];best=state['best'];passed_stages=state['passed_stages'];best_progress=state['best_progress']
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['torch_rng'])
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);optimizer.load_state_dict(state['optimizer'])
    else:
        model,_=load(c['chase'])
        # The independent new expert needs exploration toward an unfamiliar task.
        # Mean action and ALL frozen chase weights are unchanged at initialization.
        with torch.no_grad():model.actor.bias[2:]+=.75
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate'])
        save(out/'initial.pt',model,c,signature,steps=0,source=c['chase'],exploration_logstd_bias_increment=.75)
        write(out/'initialization.json',dict(source=c['chase'],source_sha256=original_sha,independent_parameters=True,
                                            exploration_logstd_bias_increment=.75,policy_gradient_to_frozen_chase=False))
    env=Env(c);guard=DestinationGuard(env.guard);env.close();pool=None
    def checkpoint(path):
        save(path,model,c,signature,steps=steps,updates=updates,index=index,stale=stale,counts=counts,best=best,
             passed_stages=passed_stages,best_progress=best_progress,optimizer=optimizer.state_dict(),
             python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),branch=spec,
             source=c['chase'],frozen_chase_sha256=original_sha,isolated_expert=spec['kind'])
    def event(**extra):
        row=dict(branch=spec['name'],stage=stages[index],steps=steps,budget=spec['steps'],time=time.time(),**extra)
        write(out/'progress.json',row)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        log(**row)
    try:
        while steps<spec['steps']:
            if (out.parent/'PAUSE').exists():
                checkpoint(out/'last.pt');event(status='paused');return dict(status='paused',steps=steps)
            if pool is None:
                event(status='initializing_workers')
                pool=Parallel(c,stages[index],spec['offset'],counts);rows=pool.initial;h=torch.zeros(c['workers'],c['hidden'])
            start=time.monotonic();roll={k:[] for k in ('obs','privileged','hidden','start','latent','logp','value','reward','done','active')}
            episodes=[];n=min(c['rollout'],int(np.ceil((spec['steps']-steps)/c['workers'])))
            for _ in range(n):
                obs=np.stack([r['obs'] for r in rows]);priv=np.stack([r['privileged'] for r in rows]);starts=np.array([r['rnn_reset'] for r in rows],np.float32)
                with torch.no_grad():
                    dist,v,nh=model(torch.from_numpy(obs)[None],h,torch.from_numpy(priv)[None],torch.from_numpy(starts)[None])
                    latent=dist.sample()[0];lp=dist.log_prob(latent[None])[0]
                following=pool.step(decode(latent.numpy(),obs));rewards=np.array([r['reward'] for r in following],np.float32)
                for j,r in enumerate(following):
                    if r['truncated']:
                        with torch.no_grad():
                            _,tv,_=model(torch.from_numpy(r['terminal_obs'])[None,None],nh[j:j+1],torch.from_numpy(r['terminal_privileged'])[None,None],torch.tensor([[float(r['terminal_reset'])]]))
                        rewards[j]+=c['gamma']*tv.item()
                    if 'episode' in r:
                        episodes.append(r['episode'])
                        with (out/'episodes.jsonl').open('a') as f:f.write(json.dumps(r['episode'],allow_nan=False)+'\n')
                data=dict(obs=obs,privileged=priv,hidden=h.numpy(),start=starts,latent=latent.numpy(),logp=lp.numpy(),value=v[0].numpy(),
                          reward=rewards,done=np.array([r['done'] for r in following],np.float32),active=np.array([r['action_active'] for r in following],np.float32))
                for key,value in data.items():roll[key].append(value)
                h=nh.detach();rows=following;steps+=c['workers'];counts=[r['episode_count'] for r in rows]
            roll={k:np.stack(v) for k,v in roll.items()}
            with torch.no_grad():
                _,last,_=model(torch.from_numpy(np.stack([r['obs'] for r in rows]))[None],h,torch.from_numpy(np.stack([r['privileged'] for r in rows]))[None],torch.tensor([[float(r['rnn_reset']) for r in rows]]))
            metrics=optimize(model,optimizer,c,roll,last[0].numpy(),guard,critic_only=updates<2)
            updates+=1;checkpoint(out/'last.pt')
            if digest(c['chase'])!=original_sha:raise AssertionError('Frozen chase checksum changed')
            event(status='training',updates=updates,critic_only=updates<=2,active_decisions=int(roll['active'].sum()),episodes=len(episodes),
                  recovered=sum(r.get('recovered',False) for r in episodes),seconds=time.monotonic()-start,**metrics)
            if stop_after is not None and steps>=stop_after and steps<spec['steps']:
                event(status='smoke_yield');return dict(status='smoke_yield',steps=steps)
            if steps%c['validate_every']==0 or steps>=spec['steps']:
                verify_manifest(c)
                pool.close();pool=None;checkpoint(out/f'step-{steps}.pt');event(status='validating')
                if smoke:
                    write(out/'complete.json',dict(status='complete',qualified=False,smoke=True,steps=steps));return json.loads((out/'complete.json').read_text())
                reports={stage:skill_evaluate(c,stage,str(out/f'step-{steps}.pt'),out/'checks'/str(steps)/stage,signature)
                         for stage in stages[:index+1]}
                if spec['kind']=='defense':
                    baseline=json.loads((Path(c['output'])/'defense_skill_baseline/summary.json').read_text())
                    r=reports['defense'];good=bool(r['enemy_control_fraction']<=.8*baseline['enemy_control_fraction'] and r['deaths']<=baseline['deaths'] and r['effective_invalid']==0)
                    progress=-r['enemy_control_fraction'];rank=(index,progress,-r['deaths'])
                else:
                    good=all(skill_pass(c,r,stage) for stage,r in reports.items());r=reports[stages[index]]
                    progress=r['recovery_rate']+.5*r['rejoin_rate']+.01*r['entered_supply']/r['n']
                    rank=(index,r['recovery_rate'],r['rejoin_rate'],-r['deaths'])
                if progress>best_progress+.001:best_progress=progress;stale=0
                else:stale+=1
                if good and (best is None or tuple(rank)>tuple(best['rank'])):
                    best=dict(steps=steps,stage=stages[index],rank=list(rank),reports=reports,qualified=index==len(stages)-1)
                    checkpoint(out/'best.pt')
                if good and stages[index] not in passed_stages:passed_stages.append(stages[index])
                event(status='validation_complete',passed=good,reports=reports,stale=stale)
                if good and index<len(stages)-1:index+=1;stale=0;best_progress=-float('inf');event(status='curriculum_promoted')
                checkpoint(out/'last.pt')
                if stale>=c['patience']:event(status='early_stop',reason='Two development checks without functional progress');break
        qualified=bool(best and best['qualified'])
        result=dict(status='complete',qualified=qualified,steps=steps,passed_stages=passed_stages,best=best,
                    checkpoint=str(out/'best.pt') if qualified else None,frozen_chase_unchanged=digest(c['chase'])==original_sha)
        if not qualified:checkpoint(out/'diagnostic.pt')
        write(out/'complete.json',result);event(status='complete',qualified=qualified);return result
    finally:
        if pool is not None:pool.close()
