"""Loaded-checkpoint GPU backward regression; diagnostic weights never selected."""
import copy
import json
from pathlib import Path
import random
import numpy as np
import torch
from rm_rl.continuous_tasks.common import ROOT,write,digest
from rm_rl.specialist7.boundary import DestinationGuard
from .env import make_env
from .model import load
from .training import require_gpu,load_data,imitation,optimize,collect_rollout


def main():
    require_gpu();random.seed(20261116);np.random.seed(20261116);torch.manual_seed(20261116)
    root=ROOT/'rm_runs/radar27_goal_contract7_gpu_mode_regression_v1';root.mkdir(parents=True,exist_ok=True)
    parent=ROOT/'rm_runs/radar27_goal_contract7_near_ppo_resume2'
    checkpoint=parent/'recovery/ppo/last.pt';c=json.loads((parent/'resolved_config.json').read_text())
    source=ROOT/'rm_runs/radar27_goal_contract7_aggressive_v2/recovery/stages/near/demonstrations/selected.json'
    data=load_data(json.loads(source.read_text())[:2]);env=make_env(c,'recovery','near')
    try:
        class Local:
            count=0
            def step(self,goals):
                row=env.step(goals[0])
                if row['done']:
                    row.update(terminal_obs=row['obs'],terminal_privileged=row['privileged'],terminal_reset=row['rnn_reset'])
                    self.count+=1;row.update(env.reset(13700113+101*self.count,('red','blue')[self.count%2]))
                row['episode_count']=self.count;return [row]
        model,state=load(checkpoint,'cuda');assert not model.training
        shadow=copy.deepcopy(model).cpu().eval();row=env.reset(13700113,'red')
        original,bootstrap,_,_,_=collect_rollout({**c,'workers':1},Local(),[row],shadow,torch.zeros(1,c['hidden']),16)
        # Repeat measured rows solely to exercise the production 128x4 tensor
        # sizes/burn-in. This is not an on-policy rollout or a performance test.
        roll={k:np.tile(v,(8,c['workers'])+(1,)*(v.ndim-2)) for k,v in original.items()}
        bootstrap=np.repeat(bootstrap,c['workers']);assert roll['obs'].shape[:2]==(128,4)
        obs=torch.as_tensor(original['obs'],device='cuda')
        negative=None
        try:
            dist,_,_=model(obs,torch.zeros(1,c['hidden'],device='cuda'))
            dist.mean.square().mean().backward()
        except RuntimeError as exc:
            if 'cudnn RNN backward can only be called in training mode' not in str(exc):raise
            negative=str(exc)
        assert negative,'Expected original inference-mode failure was not reproduced'
        optimizer=torch.optim.Adam(model.parameters(),lr=c['learning_rate']);optimizer.load_state_dict(state['optimizer'])
        actor=model.actor.weight.detach().clone();rnn=model.rnn.weight_hh_l0.detach().clone()
        assert not model.training
        metrics=optimize(model,optimizer,c,roll,bootstrap,DestinationGuard(env.guard),data,False)
        assert model.training and not shadow.training
        actor_changed=not torch.equal(actor,model.actor.weight);rnn_changed=not torch.equal(rnn,model.rnn.weight_hh_l0)
        assert actor_changed and rnn_changed and all(np.isfinite(v) for v in metrics.values())
        bc,_=load(checkpoint,'cuda');assert not bc.training
        before=bc.actor.weight.detach().clone();bc_optimizer=torch.optim.Adam(bc.parameters(),lr=c['bc_learning_rate'])
        loss,_=imitation(bc,data,c);bc_optimizer.zero_grad();loss.backward();bc_optimizer.step()
        assert bc.training and not torch.equal(before,bc.actor.weight)
        result=dict(passed=True,source=str(checkpoint),source_sha256=digest(checkpoint),device=torch.cuda.get_device_name(),
            training_source_sha256=digest(Path(__file__).with_name('training.py')),
            negative_control_error=negative,loaded_model_initial_mode='eval',learner_update_mode='train',inference_shadow_mode='eval',
            ppo_actor_changed=actor_changed,ppo_recurrent_weights_changed=rnn_changed,bc_loaded_checkpoint_backward=True,
            native_diagnostic_decisions=16,replayed_shape_check_rows=512,formal_training_decisions=0,
            metrics=metrics,scope='GPU backward correctness only; no skill/performance claim')
        write(root/'receipt.json',result);print(json.dumps(result),flush=True)
    finally:env.close()


if __name__=='__main__':main()
