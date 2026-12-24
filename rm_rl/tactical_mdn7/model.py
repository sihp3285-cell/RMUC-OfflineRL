"""358-dim Recurrent Multimodal MDN 2D Navigation Policy (`TacticalMDNPolicy`)."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import torch
from torch import nn

from rm_rl.tactical_diversity7.mdn_head import MDN2DHead

SCHEMA = "tactical_mdn7_v1"
OBS358_DIM = 358

# Canonical RMUC 2027 navigable bounding box for normalized MDN coordinates a ∈ [-1, 1]^2
X_MIN, X_MAX = 1.5, 22.5
Y_MIN, Y_MAX = 1.0, 14.0
X_MID, X_HALF = 0.5 * (X_MIN + X_MAX), 0.5 * (X_MAX - X_MIN)
Y_MID, Y_HALF = 0.5 * (Y_MIN + Y_MAX), 0.5 * (Y_MAX - Y_MIN)


def arena_to_norm(xy: np.ndarray | torch.Tensor):
    """Map canonical arena coordinates (x, y) to normalized [-1, 1]^2."""
    if isinstance(xy, torch.Tensor):
        nx = ((xy[..., 0] - X_MID) / X_HALF).clamp(-1.05, 1.05)
        ny = ((xy[..., 1] - Y_MID) / Y_HALF).clamp(-1.05, 1.05)
        return torch.stack([nx, ny], dim=-1)
    arr = np.asarray(xy, dtype=np.float32)
    nx = np.clip((arr[..., 0] - X_MID) / X_HALF, -1.05, 1.05)
    ny = np.clip((arr[..., 1] - Y_MID) / Y_HALF, -1.05, 1.05)
    return np.stack([nx, ny], axis=-1).astype(np.float32)


def norm_to_arena(a: np.ndarray | torch.Tensor):
    """Map normalized MDN coordinates [-1, 1]^2 back to canonical arena (x, y)."""
    if isinstance(a, torch.Tensor):
        x = (a[..., 0].clamp(-1.0, 1.0) * X_HALF) + X_MID
        y = (a[..., 1].clamp(-1.0, 1.0) * Y_HALF) + Y_MID
        return torch.stack([x, y], dim=-1)
    arr = np.asarray(a, dtype=np.float32)
    x = np.clip(arr[..., 0], -1.0, 1.0) * X_HALF + X_MID
    y = np.clip(arr[..., 1], -1.0, 1.0) * Y_HALF + Y_MID
    return np.stack([x, y], axis=-1).astype(np.float32)


DEFAULT_INIT_MU = tuple(
    tuple(float(v) for v in arena_to_norm(pt))
    for pt in ((11.5, 3.8), (6.0, 7.5), (16.0, 6.5))
)


class TacticalMDNPolicy(nn.Module):
    """Single-network recurrent multimodal policy: 358-dim obs -> GRU(192) -> MDN2DHead(K=3)."""

    def __init__(
        self,
        obs_dim: int = OBS358_DIM,
        hidden: int = 192,
        privileged_dim: int = 53,
        num_components: int = 3,
        min_log_std: float = -3.2,
        max_log_std: float = -1.2,
        init_mu=DEFAULT_INIT_MU,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.hidden = hidden
        self.privileged_dim = privileged_dim
        self.num_components = num_components
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std

        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.Tanh(),
        )
        self.rnn = nn.GRU(hidden, hidden)
        self.mdn = MDN2DHead(
            hidden,
            num_components=num_components,
            min_log_std=min_log_std,
            max_log_std=max_log_std,
            init_mu=init_mu if (init_mu is not None and len(init_mu) == num_components) else None,
        )
        self.critic = nn.Sequential(
            nn.Linear(hidden + privileged_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def forward(
        self,
        obs: torch.Tensor,
        hidden: torch.Tensor,
        privileged: torch.Tensor | None = None,
        starts: torch.Tensor | None = None,
    ):
        """Time-first [T, B, 358] forward pass returning (pi_logits, mu, log_std, value, next_h)."""
        t, b, _ = obs.shape
        z = self.encoder(obs)
        if starts is None or not starts.any():
            states, h = self.rnn(z, hidden[None])
        else:
            parts = []
            h = hidden[None]
            for i in range(t):
                h = h * (1.0 - starts[i].float())[None, :, None]
                part, h = self.rnn(z[i : i + 1], h)
                parts.append(part)
            states = torch.cat(parts, dim=0)
        pi_logits, mu, log_std = self.mdn(states)
        val = None if privileged is None else self.critic(torch.cat([states.detach(), privileged], -1)).squeeze(-1)
        return pi_logits, mu, log_std, val, h[0]


def save_mdn_ckpt(path: str | Path, model: TacticalMDNPolicy, config: dict, signature: str, **extra) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "schema": SCHEMA,
            "obs_dim": model.obs_dim,
            "hidden": model.hidden,
            "privileged_dim": model.privileged_dim,
            "num_components": model.num_components,
            "min_log_std": model.min_log_std,
            "max_log_std": model.max_log_std,
            "model": model.state_dict(),
            "signature": signature,
            "config_keys": sorted(config.keys()),
            **extra,
        },
        tmp,
    )
    tmp.replace(path)


def load_mdn_ckpt(path: str | Path, device: str = "cpu") -> tuple[TacticalMDNPolicy, dict]:
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if payload.get("schema") != SCHEMA:
        raise ValueError(f"Unsupported MDN schema: {payload.get('schema')}")
    model = TacticalMDNPolicy(
        obs_dim=int(payload["obs_dim"]),
        hidden=int(payload["hidden"]),
        privileged_dim=int(payload["privileged_dim"]),
        num_components=int(payload["num_components"]),
        min_log_std=float(payload.get("min_log_std", -3.0)),
        max_log_std=float(payload.get("max_log_std", 0.2)),
    ).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, payload
