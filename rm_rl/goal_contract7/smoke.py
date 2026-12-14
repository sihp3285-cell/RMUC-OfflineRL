"""One genuine BC update plus recurrent PPO update, <=64 native decisions/branch."""
from pathlib import Path
import copy
import numpy as np
import torch
from rm_rl.continuous_tasks.common import write
from rm_rl.specialist7.boundary import DestinationGuard
from .env import make_env
from .model import migrate,save
from .training import require_gpu,imitation,optimize,collect_rollout
from .common import inverse_decode


def native_smoke(c,root):
    require_gpu();root=Path(root);root.mkdir(parents=True,exist_ok=True)
    env=make_env(c,c['kind'],'near' if c['kind']=='recovery' else 'turn');data={k:[] for k in ('obs','goal','latent','start','weight')}
    try:
        row=env.reset(c['train_seed_start']+90000,'red')
        for _ in range(16):
            goal=env.teacher_goal()
            for k,v in dict(obs=row['obs'],goal=goal,latent=inverse_decode(goal,row['obs']),start=float(row['rnn_reset']),weight=float(row['decision_active'])).items():data[k].append(v)
            row=env.step(goal)
            if row['done']:break
        episode={k:np.asarray(v,np.float32) for k,v in data.items()}
        model,_=migrate(c['initial_checkpoint']);model.cuda();optimizer=torch.optim.Adam(model.parameters(),lr=c['bc_learning_rate'])
        before={k:v.detach().clone() for k,v in model.named_parameters()}
        loss,metrics=imitation(model,[episode],c);optimizer.zero_grad();loss.backward();optimizer.step()
        bc_changes=sum(not torch.equal(before[k],v) for k,v in model.named_parameters())
        class Local:
            def step(self,goals):
                row=env.step(goals[0])
                if row['done']:
                    row.update(terminal_obs=row['obs'],terminal_privileged=row['privileged'],terminal_reset=row['rnn_reset'])
                    row.update(env.reset(c['train_seed_start']+90101,'blue'))
                row['episode_count']=1;return [row]
        local={**c,'workers':1,'sequence':16,'burn_in':4,'ppo_epochs':1}
        row=env.reset(c['train_seed_start']+90101,'blue');shadow=copy.deepcopy(model).cpu().eval()
        roll,bootstrap,_,_,_=collect_rollout(local,Local(),[row],shadow,torch.zeros(1,c['hidden']),48)
        actor_before=model.actor.weight.detach().clone() if hasattr(model.actor,'weight') else {k:v.detach().clone() for k,v in model.actor.named_parameters()}
        metrics.update(optimize(model,optimizer,local,roll,bootstrap,DestinationGuard(env.guard),[episode],False))
        if isinstance(actor_before,dict):actor_changed=any(not torch.equal(actor_before[k],v) for k,v in model.actor.named_parameters())
        else:actor_changed=not torch.equal(actor_before,model.actor.weight)
        assert bc_changes>0 and actor_changed
        save(root/'native-update.pt',model,c,'native_smoke',steps=0,smoke_native_decisions=len(episode['obs'])+48,formal_training=False)
        result=dict(passed=True,kind=c['kind'],native_decisions=len(episode['obs'])+48,bc_updates=1,ppo_updates=1,
            actor_changed=actor_changed,bc_changed_tensors=bc_changes,device='cuda',metrics=metrics)
        write(root/'receipt.json',result);return result
    finally:env.close()


if __name__=='__main__':
    import argparse,json
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--output',required=True)
    a=p.parse_args();c=json.loads(Path(a.config).read_text());out=Path(a.output)
    for kind,source in [('chase',c['chase']),('recovery',c['current_recovery'])]:
        print(native_smoke({**c,'kind':kind,'initial_checkpoint':source},out/kind),flush=True)
