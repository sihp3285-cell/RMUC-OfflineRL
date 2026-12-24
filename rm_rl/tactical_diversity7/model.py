"""358-input Tactical Residual Chase Policy; zero-initialized migration preserves frozen chase/best.pt at step 0."""
from __future__ import annotations

from pathlib import Path
import torch
from torch import nn

from rm_rl.continuous_recovery.model import Policy as BaseRecoveryPolicy, load as load_chase334
from rm_rl.continuous_scratch.model import Distribution
from .features import BASE_DIM, OBS_DIM, TACTICAL_DIM, TACTICAL_FIELDS

SCHEMA = "radar27-tactical-diversity7-v1"


class TacticalResidualEncoder(nn.Module):
    """Combines frozen/pretrained 334-dim encoder with a zero-initialized 24-dim tactical branch."""

    def __init__(self, base_encoder: nn.Module):
        super().__init__()
        self.base = base_encoder
        self.tactical = nn.Sequential(
            nn.Linear(TACTICAL_DIM, 48),
            nn.LayerNorm(48),
            nn.Tanh(),
            nn.Linear(48, 96),
        )
        nn.init.zeros_(self.tactical[-1].weight)
        nn.init.zeros_(self.tactical[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        if obs.shape[-1] != OBS_DIM:
            raise ValueError(f"TacticalChasePolicy expects {OBS_DIM} inputs, got {obs.shape[-1]}")
        return self.base(obs[..., :BASE_DIM]) + self.tactical(obs[..., BASE_DIM:])


class TacticalChasePolicy(BaseRecoveryPolicy):
    def __init__(self, grid, polygons, hidden: int = 128):
        super().__init__(grid, polygons, hidden)
        self.encoder = TacticalResidualEncoder(self.encoder)

    def forward(self, obs: torch.Tensor, hidden: torch.Tensor, privileged=None, starts=None):
        t, b, _ = obs.shape
        base334 = obs[..., :BASE_DIM]
        encoded = self.encoder(obs) + self.semantic(self.semantic_features(base334))
        z = torch.cat([encoded, self.relations(base334), self.map_encoder(self.map_grid).expand(t, b, -1)], -1)
        if starts is None or not starts.any():
            states, h = self.rnn(z, hidden[None])
        else:
            parts = []
            h = hidden[None]
            for i in range(t):
                h = h * (1.0 - starts[i].float())[None, :, None]
                part, h = self.rnn(z[i : i + 1], h)
                parts.append(part)
            states = torch.cat(parts)
        raw = self.actor(states)
        value = None if privileged is None else self.critic(torch.cat([states.detach(), privileged], -1)).squeeze(-1)
        return Distribution(raw[..., :2], raw[..., 2:], base334), value, h[0]


def migrate_from_chase334(source_ckpt: str | Path) -> tuple[TacticalChasePolicy, dict]:
    """Migrate frozen 334-dim `chase/best.pt` to 358-dim `TacticalChasePolicy` with exact step-0 equivalence."""
    old, state = load_chase334(source_ckpt)
    model = TacticalChasePolicy(old.map_grid[0].numpy(), old.polygons, old.hidden)
    remapped = {
        ("encoder.base." + k[len("encoder.") :] if k.startswith("encoder.") else k): v
        for k, v in old.state_dict().items()
    }
    res = model.load_state_dict(remapped, strict=False)
    assert all(k.startswith("encoder.tactical.") for k in res.missing_keys) and not res.unexpected_keys
    return model, state


def save_tactical_ckpt(path: str | Path, model: TacticalChasePolicy, config: dict, signature: str, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "tactical_fields": list(TACTICAL_FIELDS),
            "state_dict": model.state_dict(),
            "polygons": model.polygons,
            "config": config,
            "fingerprint": signature,
            **extra,
        },
        tmp,
    )
    tmp.replace(path)


def load_tactical_ckpt(path: str | Path, device: str = "cpu") -> tuple[TacticalChasePolicy, dict]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("schema") != SCHEMA or state.get("tactical_fields") != list(TACTICAL_FIELDS):
        raise ValueError(f"Invalid tactical checkpoint schema in {path}")
    hidden = int(state.get("config", {}).get("hidden", 128))
    model = TacticalChasePolicy(state["state_dict"]["map_grid"][0].numpy(), state["polygons"], hidden)
    model.load_state_dict(state["state_dict"])
    return model.to(device).eval(), state
