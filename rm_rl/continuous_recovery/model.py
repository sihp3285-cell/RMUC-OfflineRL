"""Exact scratch-policy migration with zero-initialized static semantic features."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from rm_rl.continuous_scratch.model import Policy as Base, Distribution, SELF_X, SELF_Y

SCHEMA = 'radar27-recovery7-v1'


class Policy(Base):
    def __init__(self, grid, polygons, hidden=128):
        super().__init__(grid, 53, hidden)
        # Polygon vertices are pre-match public geometry in red-canonical space.
        self.polygons = [np.asarray(p, np.float32).tolist() for p in polygons]
        self.semantic = nn.Sequential(nn.Linear(24, 32), nn.Tanh(), nn.Linear(32, 96))
        nn.init.zeros_(self.semantic[-1].weight); nn.init.zeros_(self.semantic[-1].bias)

    def semantic_features(self, obs):
        xy = torch.stack([obs[..., SELF_X] * 28., obs[..., SELF_Y] * 15.], -1)
        available = obs[..., SELF_X+1] * obs[..., SELF_Y+1]
        result = []
        for polygon in self.polygons:
            a = obs.new_tensor(polygon); b = a.roll(-1, 0); edge = b-a
            offset = xy[..., None, :] - a
            t = ((offset*edge).sum(-1)/edge.square().sum(-1).clamp_min(1e-8)).clamp(0, 1)
            nearest = a + t[..., None]*edge
            delta = nearest - xy[..., None, :]
            d2 = delta.square().sum(-1)
            index = d2.argmin(-1)
            chosen = delta.gather(-2, index[..., None, None].expand(*index.shape, 1, 2)).squeeze(-2)
            x, y = xy[..., 0, None], xy[..., 1, None]
            dy = b[:, 1]-a[:, 1]
            denominator = torch.where(dy.abs() < 1e-8, torch.ones_like(dy), dy)
            cross = ((a[:, 1] > y) != (b[:, 1] > y)) & (x < (b[:, 0]-a[:, 0])*(y-a[:, 1])/denominator + a[:, 0])
            inside = (cross.sum(-1) % 2).float()
            result.extend([chosen[..., 0]/28., chosen[..., 1]/15., d2.min(-1).values.clamp_min(1e-10).sqrt()/32., inside])
        return torch.stack(result, -1) * available[..., None]

    def forward(self, obs, hidden, privileged=None, starts=None):
        t, b, _ = obs.shape
        encoded = self.encoder(obs) + self.semantic(self.semantic_features(obs))
        z = torch.cat([encoded, self.relations(obs), self.map_encoder(self.map_grid).expand(t,b,-1)], -1)
        if starts is None or not starts.any():
            states, h = self.rnn(z, hidden[None])
        else:
            parts = []; h = hidden[None]
            for i in range(t):
                h = h*(1-starts[i].float())[None,:,None]
                part,h = self.rnn(z[i:i+1],h); parts.append(part)
            states = torch.cat(parts)
        raw = self.actor(states)
        value = None if privileged is None else self.critic(torch.cat([states.detach(), privileged], -1)).squeeze(-1)
        return Distribution(raw[...,:2],raw[...,2:],obs), value, h[0]


def migrate(source, arena):
    from rm_rl.continuous_scratch.train import load_model as load_original
    original, _ = load_original(source)
    polygons = [next(z for z in arena['zones'] if z['id']==side+'_'+kind)['polygon']
                for side in ('red','blue') for kind in ('supply','central','outpost')]
    model = Policy(original.map_grid[0].numpy(), polygons, original.hidden)
    result = model.load_state_dict(original.state_dict(), strict=False)
    assert all(k.startswith('semantic.') for k in result.missing_keys) and not result.unexpected_keys
    return model


def save(path, model, config, signature, **extra):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix('.tmp')
    torch.save(dict(schema=SCHEMA,state_dict=model.state_dict(),polygons=model.polygons,
                    config=config,fingerprint=signature,**extra),tmp); tmp.replace(path)


def load(path):
    state=torch.load(path,map_location='cpu',weights_only=False)
    if state.get('schema')!=SCHEMA:raise ValueError('Wrong recovery checkpoint schema')
    model=Policy(state['state_dict']['map_grid'][0].numpy(),state['polygons'],state['config']['hidden'])
    model.load_state_dict(state['state_dict']);model.eval();return model,state
