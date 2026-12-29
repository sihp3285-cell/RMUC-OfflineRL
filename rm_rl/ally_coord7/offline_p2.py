"""Offline P2 experiments. No imports from the trainer, no run-directory writes."""
import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.distributions import Categorical, Normal

from .schedule import AdaptivePPOScheduler


def replay(rows, mode="adaptive", target_kl=.028, state=None):
    """Sensitivity only: logs contain rounded post-update diagnostics, not optimizer inputs."""
    scheduler = AdaptivePPOScheduler(mode, target_kl)
    if state is not None:
        scheduler.load_state_dict(state)
        if (scheduler.mode, scheduler.target_kl) != (mode, target_kl):
            raise ValueError("scheduler configuration mismatch")
    history = []
    for row in rows:
        if row["phase"] == "critic_warmup":
            continue
        scheduler.step(row)
        history.append(dict(steps=row["steps"], **scheduler.state_dict()))
    return dict(approximate=True, history=history, next_state=scheduler.state_dict())


class HybridHead(nn.Module):
    """Masked discrete choice and bounded local offset. Score stored pre-tanh latents."""
    def __init__(self, hidden, anchors, radius):
        super().__init__()
        centers = torch.as_tensor(anchors, dtype=torch.float32).detach().clone()
        if centers.ndim != 2 or not len(centers) or centers.size(1) != 2 or not centers.isfinite().all():
            raise ValueError("expected finite [K,2] anchors")
        if not 0 < radius < float("inf"):
            raise ValueError("invalid radius")
        self.register_buffer("anchors", centers)
        self.register_buffer("radius", torch.tensor(float(radius)))
        self.head = nn.Linear(hidden, 5 * len(centers))

    def forward(self, features, valid, *, action=None, deterministic=False):
        """action=(index, latent) for replay, using the exact same saved validity mask."""
        out = self.head(features).unflatten(-1, (len(self.anchors), 5))
        if valid.dtype != torch.bool or valid.shape != out.shape[:-1] or not valid.any(-1).all():
            raise ValueError("each sample requires a nonempty boolean mask")
        choice = Categorical(logits=out[..., 0].masked_fill(~valid, -torch.inf))
        if action is None:
            idx = choice.logits.argmax(-1) if deterministic else choice.sample()
        else:
            idx, latent = action
            if idx.shape != features.shape[:-1] or latent.shape != (*idx.shape, 2):
                raise ValueError("invalid replay shape")
            if not valid.gather(-1, idx.unsqueeze(-1)).all():
                raise ValueError("invalid replay choice")
        params = out.gather(-2, idx[..., None, None].expand(*idx.shape, 1, 5)).squeeze(-2)
        offset = Normal(params[..., 1:3], params[..., 3:].clamp(-5, 2).exp())
        if action is None:
            latent = offset.mean if deterministic else offset.sample()
        point = self.anchors[idx] + self.radius * latent.tanh()
        logp = choice.log_prob(idx) + offset.log_prob(latent).sum(-1)
        return point, idx, latent, logp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Approximate scheduler sensitivity, not training results")
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--target-kl", type=float, default=.028)
    args = parser.parse_args()
    for path in args.logs:
        rows = json.loads(path.read_text())["logs"]
        print(json.dumps(dict(file=str(path), steps=rows[-1]["steps"],
                              approximate=True, **{m: replay(rows, m, args.target_kl)["next_state"]
                                                  for m in ("fixed", "adaptive")}), allow_nan=False))
