"""Recurrent relative-coordinate policy initialized entirely at random."""
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal
from rm_rl.waypoint.protocol27 import FIELD_INDEX
from rm_rl.continuous.control import OBS_DIM, SCALE

SELF_X=3*FIELD_INDEX['ally.7.x']
SELF_Y=3*FIELD_INDEX['ally.7.y']


def decode(latent,obs):
    """An offset spans every field coordinate; there are no anchor points.

    The reference is the RECEIVED robot position, never simulator truth.
    Missing localization is handled by the command boundary, not this function.
    """
    origin=np.clip(np.stack([obs[...,SELF_X],obs[...,SELF_Y]],-1),0,1)*SCALE
    unit=np.tanh(latent)
    span=np.where(unit>=0,SCALE-origin,origin)
    return (origin+unit*span).astype(np.float32)


def decode_tensor(latent,obs):
    origin=torch.stack([obs[...,SELF_X],obs[...,SELF_Y]],-1).clamp(0,1)
    scale=latent.new_tensor(SCALE)
    unit=latent.tanh()
    return (origin+unit*torch.where(unit>=0,1-origin,origin))*scale


class Distribution:
    def __init__(self,mean,logstd,obs):
        self.mean=mean
        self.normal=Normal(mean,logstd.clamp(-2.8,.5).exp())
        self.origin=torch.stack([obs[...,SELF_X],obs[...,SELF_Y]],-1).clamp(.001,.999)

    def sample(self,deterministic=False):
        return self.mean if deterministic else self.normal.sample()

    def log_prob(self,latent):
        # State-conditioned, piecewise-bijective coordinate conversion has the
        # same Jacobian for old/new policies on each PPO row; it cancels.
        return self.normal.log_prob(latent).sum(-1)

    def exploration_bonus(self):
        # Monte Carlo entropy of transformed normalized coordinates (not an
        # untransformed Gaussian bound that rewards saturating the field edge).
        z=self.normal.rsample()
        log_tanh_jacobian=2*(math.log(2)-z-torch.nn.functional.softplus(-2*z))
        span=torch.where(z>=0,1-self.origin,self.origin)
        return (self.normal.entropy()+log_tanh_jacobian+span.log()).sum(-1)


class Policy(nn.Module):
    def __init__(self,map_grid,privileged_dim=53,hidden=128):
        super().__init__()
        self.hidden=hidden;self.privileged_dim=privileged_dim
        self.register_buffer('map_grid',torch.as_tensor(map_grid,dtype=torch.float32)[None])
        self.encoder=nn.Sequential(nn.Linear(OBS_DIM,96),nn.LayerNorm(96),nn.Tanh())
        self.entity=nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,16),nn.Tanh())
        self.map_encoder=nn.Sequential(nn.Conv2d(3,8,3,2,1),nn.ReLU(),nn.Conv2d(8,16,3,2,1),nn.ReLU(),
            nn.AdaptiveAvgPool2d((2,4)),nn.Flatten(),nn.Linear(128,32),nn.Tanh())
        self.rnn=nn.GRU(96+64+32,hidden)
        self.actor=nn.Linear(hidden,4)
        nn.init.normal_(self.actor.weight,std=.01)
        nn.init.zeros_(self.actor.bias)
        with torch.no_grad():self.actor.bias[2:]=-.4
        self.critic=nn.Sequential(nn.Linear(hidden+privileged_dim,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))

    def relations(self,x):
        values=[]
        for slot in (1,3,4,7):
            ix,iy=(3*FIELD_INDEX[f'enemy.{slot}.{k}'] for k in ('x','y'))
            ih=3*FIELD_INDEX[f'enemy.{slot}.hp'];ia=3*FIELD_INDEX[f'enemy.{slot}.alive']
            available=x[...,ix+1]*x[...,iy+1]*x[...,SELF_X+1]*x[...,SELF_Y+1]
            dx=(x[...,ix]-x[...,SELF_X])*available
            dy=(x[...,iy]-x[...,SELF_Y])*available
            entity=torch.stack([dx,dy,(dx.square()+dy.square()+1e-8).sqrt(),available,
                                 x[...,ih],x[...,ih+1],x[...,ia],x[...,ix+2]],-1)
            values.append(self.entity(entity))
        return torch.cat(values,-1)

    def forward(self,obs,hidden,privileged=None,starts=None):
        t,b,_=obs.shape
        z=torch.cat([self.encoder(obs),self.relations(obs),self.map_encoder(self.map_grid).expand(t,b,-1)],-1)
        if starts is None or not starts.any():states,h=self.rnn(z,hidden[None])
        else:
            parts=[];h=hidden[None]
            for i in range(t):
                h=h*(1-starts[i].float())[None,:,None]
                part,h=self.rnn(z[i:i+1],h);parts.append(part)
            states=torch.cat(parts)
        raw=self.actor(states)
        dist=Distribution(raw[...,:2],raw[...,2:],obs)
        value=None if privileged is None else self.critic(torch.cat([states.detach(),privileged],-1)).squeeze(-1)
        return dist,value,h[0]
