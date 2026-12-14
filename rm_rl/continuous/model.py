"""Recurrent continuous mixture actor and isolated privileged critic."""
import math
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical, Normal
from .control import OBS_DIM, SCALE


class CoordinateDistribution:
    def __init__(self, logits, means, logstd):
        self.logits = logits
        self.means = means
        self.logstd = logstd.clamp(-3.5, -.5)
        self.normal = Normal(means, self.logstd.exp())

    def log_prob(self, latent):
        # PPO stores pre-tanh actions. The fixed bijection's Jacobian cancels in
        # likelihood ratios; BC likewise differs only by a target-only constant.
        return torch.logsumexp(self.logits.log_softmax(-1)+self.normal.log_prob(latent.unsqueeze(-2)).sum(-1), -1)

    def sample(self, deterministic=False):
        component = self.logits.argmax(-1) if deterministic else Categorical(logits=self.logits).sample()
        values = self.means if deterministic else self.normal.sample()
        return values.gather(-2, component[..., None, None].expand(*component.shape, 1, 2)).squeeze(-2)

    def exploration_bonus(self):
        # Upper bound (component entropy + weighted normal entropy), explicitly
        # not the exact entropy of the transformed mixture distribution.
        p = self.logits.softmax(-1)
        return Categorical(logits=self.logits).entropy()+(p*self.normal.entropy().sum(-1)).sum(-1)


class Policy(nn.Module):
    def __init__(self, map_grid, privileged_dim, hidden=128, components=5):
        super().__init__()
        self.hidden, self.components, self.privileged_dim = hidden, components, privileged_dim
        self.register_buffer('map_grid', torch.as_tensor(map_grid, dtype=torch.float32).unsqueeze(0))
        self.encoder = nn.Sequential(nn.Linear(OBS_DIM,128),nn.LayerNorm(128),nn.Tanh())
        self.map_encoder = nn.Sequential(nn.Conv2d(3,8,3,2,1),nn.ReLU(),nn.Conv2d(8,16,3,2,1),nn.ReLU(),
                                         nn.AdaptiveAvgPool2d((2,4)),nn.Flatten(),nn.Linear(128,32),nn.Tanh())
        self.rnn = nn.GRU(160,hidden)
        self.actor = nn.Linear(hidden,components*5)
        self.critic = nn.Sequential(nn.Linear(hidden+privileged_dim,128),nn.Tanh(),nn.Linear(128,128),nn.Tanh(),nn.Linear(128,1))
        nn.init.normal_(self.actor.weight, std=.001)
        nn.init.zeros_(self.actor.bias)
        with torch.no_grad():
            self.actor.bias[components*3:] = -2.5

    def initialize_centres(self, points):
        points = np.asarray(points, dtype=np.float32)
        if points.shape != (self.components,2):
            raise ValueError('warm-start centres do not match mixture size')
        with torch.no_grad():
            self.actor.bias[self.components:self.components*3].copy_(torch.from_numpy(np.arctanh(np.clip(2*points/SCALE-1,-.999,.999))).flatten())

    def forward(self, obs, hidden, privileged=None, starts=None):
        # Shape: time, batch, features. Memory persists across rollout boundaries.
        t,b,_ = obs.shape
        mapped = self.map_encoder(self.map_grid).expand(t,b,-1)
        encoded = torch.cat([self.encoder(obs),mapped],-1)
        if starts is None or not starts.any():
            states, h = self.rnn(encoded,hidden.unsqueeze(0))
        else:
            states=[];h=hidden.unsqueeze(0)
            for i in range(t):
                h = h*(1-starts[i].float())[None,:,None]
                z,h=self.rnn(encoded[i:i+1],h);states.append(z)
            states=torch.cat(states)
        raw=self.actor(states);k=self.components
        dist=CoordinateDistribution(raw[...,:k],raw[...,k:3*k].reshape(t,b,k,2),raw[...,3*k:].reshape(t,b,k,2))
        value=None if privileged is None else self.critic(torch.cat([states.detach(),privileged],-1)).squeeze(-1)
        return dist,value,h.squeeze(0)


def coordinates(latent):
    return (np.tanh(latent)+1)*.5*SCALE


def advantages(rewards, values, dones, last_value, gamma, lam):
    result=np.zeros_like(rewards);carry=np.zeros_like(last_value)
    for t in reversed(range(len(rewards))):
        future=last_value if t==len(rewards)-1 else values[t+1]
        alive=1-dones[t]
        delta=rewards[t]+gamma*future*alive-values[t]
        carry=delta+gamma*lam*alive*carry
        result[t]=carry
    return result,result+values
