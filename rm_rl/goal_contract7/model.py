"""Explicit 366-input schema; exact zero-conditioned migration of old experts."""
from pathlib import Path
import torch
from torch import nn
from rm_rl.continuous_recovery.model import Policy as Original,load as load_original
from .task import BASE_DIM,OBS_DIM,GOAL_FIELDS

SCHEMA='radar27-goal-contract7-v1'


class GoalEncoder(nn.Module):
    def __init__(self,base):
        super().__init__();self.base=base
        self.condition=nn.Sequential(nn.Linear(len(GOAL_FIELDS),32),nn.Tanh(),nn.Linear(32,96))
        nn.init.zeros_(self.condition[-1].weight);nn.init.zeros_(self.condition[-1].bias)

    def forward(self,obs):
        if obs.shape[-1]!=OBS_DIM:raise ValueError('Goal contract requires exactly366 inputs')
        return self.base(obs[...,:BASE_DIM])+self.condition(obs[...,BASE_DIM:])


class Policy(Original):
    def __init__(self,grid,polygons,hidden=128):
        super().__init__(grid,polygons,hidden);self.encoder=GoalEncoder(self.encoder)


def migrate(source):
    old,state=load_original(source)
    model=Policy(old.map_grid[0].numpy(),old.polygons,old.hidden)
    weights={('encoder.base.'+k[len('encoder.'):] if k.startswith('encoder.') else k):v for k,v in old.state_dict().items()}
    result=model.load_state_dict(weights,strict=False)
    assert all(k.startswith('encoder.condition.') for k in result.missing_keys) and not result.unexpected_keys
    return model,state


def save(path,model,c,signature,**extra):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    torch.save(dict(schema=SCHEMA,input_fields=list(GOAL_FIELDS),state_dict=model.state_dict(),polygons=model.polygons,
        config=c,fingerprint=signature,**extra),tmp);tmp.replace(path)


def load(path,device='cpu'):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema')!=SCHEMA or state.get('input_fields')!=list(GOAL_FIELDS):raise ValueError('Wrong goal-conditioned schema')
    model=Policy(state['state_dict']['map_grid'][0].numpy(),state['polygons'],state['config']['hidden'])
    model.load_state_dict(state['state_dict']);return model.to(device).eval(),state
