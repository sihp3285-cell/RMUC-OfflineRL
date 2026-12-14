"""A 374-input recovery policy with an output-equivalent legacy initialization."""
from pathlib import Path

import torch
from torch import nn

from rm_rl.goal_contract7.model import Policy as LegacyPolicy, load as load_legacy
from rm_rl.goal_contract7.task import GOAL_FIELDS, OBS_DIM as LEGACY_DIM

from .relay import FEATURE_NAMES

SCHEMA = 'radar27-service-feedback-v1'
OBS_DIM = LEGACY_DIM + len(FEATURE_NAMES)


class FeedbackEncoder(nn.Module):
    def __init__(self, legacy):
        super().__init__()
        self.legacy = legacy
        self.condition = nn.Sequential(nn.Linear(len(FEATURE_NAMES), 16), nn.Tanh(), nn.Linear(16, 96))
        nn.init.zeros_(self.condition[-1].weight)
        nn.init.zeros_(self.condition[-1].bias)

    def forward(self, obs):
        if obs.shape[-1] != OBS_DIM:
            raise ValueError(f'Expected {OBS_DIM} service observation features')
        return self.legacy(obs[..., :LEGACY_DIM]) + self.condition(obs[..., LEGACY_DIM:])


class Policy(LegacyPolicy):
    def __init__(self, grid, polygons, hidden=128):
        super().__init__(grid, polygons, hidden)
        self.encoder = FeedbackEncoder(self.encoder)


def migrate(path):
    original, _ = load_legacy(path)
    model = Policy(original.map_grid[0].numpy(), original.polygons, original.hidden)
    state = {
        f'encoder.legacy.{key[len("encoder."):]}' if key.startswith('encoder.') else key: value
        for key, value in original.state_dict().items()
    }
    result = model.load_state_dict(state, strict=False)
    if result.unexpected_keys or set(result.missing_keys) != {
        'encoder.condition.0.weight', 'encoder.condition.0.bias',
        'encoder.condition.2.weight', 'encoder.condition.2.bias',
    }:
        raise ValueError('Unexpected checkpoint layout during service feedback migration')
    return model.eval()


def save(path, model, source_sha256):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    torch.save(dict(schema=SCHEMA, input_fields=list(GOAL_FIELDS + FEATURE_NAMES),
                    observation_dim=OBS_DIM,
                    hidden=model.hidden, polygons=model.polygons, state_dict=model.state_dict(),
                    source_sha256=source_sha256, initialization='zero_feedback_branch'), temp)
    temp.replace(path)


def load(path):
    data = torch.load(path, map_location='cpu', weights_only=False)
    if (data.get('schema') != SCHEMA or data.get('observation_dim') != OBS_DIM
            or data.get('input_fields') != list(GOAL_FIELDS + FEATURE_NAMES)):
        raise ValueError('Wrong service feedback checkpoint schema')
    state = data['state_dict']
    model = Policy(state['map_grid'][0].numpy(), data['polygons'], data['hidden'])
    model.load_state_dict(state)
    return model.eval()
