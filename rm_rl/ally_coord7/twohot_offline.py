"""Offline critic experiment only. Never imported by the live PPO runner."""
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .ppo_core import clipped_value_loss


@dataclass(frozen=True)
class ValueBatch:
    loss: torch.Tensor
    raw_mse: torch.Tensor
    saturated: int
    count: int


def value_batch(head, logits, returns, active, *, old_values=None, cfg=None, scale=1.,
                auxiliary_weight=0.):
    """Raw-return symlog CE. Only an explicit scalar auxiliary uses PPO clipping.

    Keep the support fixed across normalizer updates so bootstrap values and
    old_values always share units. Callers must skip optimizer steps on count=0.
    """
    if active.dtype != torch.bool or active.shape != returns.shape or (
            logits.shape != (*returns.shape, head.support.numel())):
        raise ValueError("invalid two-hot batch")
    if not 0 <= auxiliary_weight < float("inf"):
        raise ValueError("invalid scalar auxiliary weight")
    if auxiliary_weight:
        if cfg is None or old_values is None or old_values.shape != returns.shape:
            raise ValueError("scalar auxiliary requires old values and PPO config")
        scale = torch.as_tensor(scale, device=logits.device).detach()
        if scale.ndim or not torch.isfinite(scale) or scale <= 0:
            raise ValueError("invalid return scale")
    elif cfg is not None and cfg.clip_v is not None:
        raise ValueError("categorical CE alone requires clip_v=None")
    selected = logits[active].float()
    if not len(selected):
        return ValueBatch(selected.sum(), selected.detach().sum(), 0, 0)
    if not torch.isfinite(selected).all():
        raise ValueError("nonfinite active logits")
    target = returns[active].detach().float()
    labels = head.targets(target)
    loss = F.cross_entropy(selected, labels)
    prediction = head.decode(selected)
    if auxiliary_weight:
        old = old_values[active].detach().float()
        if not torch.isfinite(old).all():
            raise ValueError("nonfinite old values")
        loss = loss + auxiliary_weight * clipped_value_loss(prediction, old, target, cfg, scale)
    mse = (prediction.detach().double() - target.double()).square().mean()
    saturated = torch.log1p(target.abs()) > head.support[-1]
    return ValueBatch(loss, mse, int(saturated.sum()), len(target))


def warmup(model, optimizer, normalizer, inputs, returns, active, steps=10):
    """One rollout, one moment update, repeated critic-only fitting on ProbePolicy."""
    if model.variant != "twohot" or steps < 1:
        raise ValueError("expected twohot probe and positive steps")
    allowed = {id(p) for p in model.critic.parameters()}
    if any(id(p) not in allowed for group in optimizer.param_groups for p in group["params"]):
        raise ValueError("critic optimizer only")
    history = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        _, logits = model.with_logits(*inputs)
        batch = value_batch(model.adapter, logits, returns, active)
        if not batch.count:
            break
        if step == 0:
            normalizer.update(returns, active)
        batch.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.critic.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        history.append((float(batch.loss.detach()), float(batch.raw_mse), batch.saturated))
    return history
