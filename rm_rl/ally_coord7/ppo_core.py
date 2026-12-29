"""Time-major recurrent PPO. Actions are samples before coordinate decoding."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True)
class PPOConfig:
    epochs: int = 4
    chunk_len: int = 32
    minibatch_chunks: int = 8
    clip_eps: float = .2
    clip_v: float | None = .2  # units of running standard deviation
    huber_delta: float = 1.
    value_coef: float = .5
    ent_coef: float = .001
    bal_coef: float = .01
    max_grad_norm: float = .5
    target_kl: float | None = .02
    cat_ent_coef: float = 0.
    cond_ent_penalty: float = 0.
    mode_loss_scale: float = 1.
    critic_max_grad_norm: float = .5
    balance_scope: str = "minibatch"


class RunningReturnNormalizer(nn.Module):
    """Population moments, checkpointable independently of the raw-value critic."""
    def __init__(self, min_std=1.):
        super().__init__()
        if min_std <= 0:
            raise ValueError("min_std must be positive")
        self.min_std = min_std
        for key in ("count", "mean", "m2"):
            self.register_buffer(key, torch.zeros((), dtype=torch.float64))

    @torch.no_grad()
    def update(self, returns, active=None):
        x = returns if active is None else returns[active.bool()]
        if not x.numel():
            return
        self.to(x.device)
        variance, mean = torch.var_mean(x.double(), unbiased=False)
        if not torch.isfinite(variance + mean):
            raise ValueError("nonfinite active returns")
        n = x.numel()
        total = self.count + n
        delta = mean - self.mean
        self.m2.add_(variance * n + delta.square() * self.count * n / total)
        self.mean.add_(delta * n / total)
        self.count.copy_(total)

    @property
    def std(self):
        return (self.m2 / self.count.clamp_min(1)).sqrt().clamp_min(self.min_std)

    def normalize(self, x):
        return (x - self.mean) / self.std


def _selected(x, comp):
    idx = comp.long()[..., None, None].expand(*comp.shape, 1, x.size(-1))
    return x.gather(-2, idx).squeeze(-2).float()


def hierarchical_log_prob(pi_logits, mu, log_std, actions, comp_idx, mode_decision_mask, *, mode_loss_scale=1.):
    """Joint log density at renewal, conditional Gaussian density during a hold."""
    logs = _selected(log_std, comp_idx)
    z = (actions.float() - _selected(mu, comp_idx)) * (-logs).exp()
    lp = (-.5 * z.square() - logs - .5 * math.log(2 * math.pi)).sum(-1)
    mode = pi_logits.float().log_softmax(-1).gather(-1, comp_idx.long()[..., None])
    # Change only the score gradient, never the likelihood ratio or KL.
    if mode_loss_scale != 1.:
        mode = mode.detach() + mode_loss_scale * (mode - mode.detach())
    return lp + mode.squeeze(-1).masked_fill(~mode_decision_mask.bool(), 0.)


def clipped_value_loss(values, old_values, returns, cfg, scale=1.):
    # Centering cancels in the residual. Leave predictions and GAE in raw units.
    error = (values - returns) / scale
    def huber(e):
        return F.huber_loss(e, torch.zeros_like(e), reduction="none", delta=cfg.huber_delta)
    loss = huber(error)
    if cfg.clip_v is not None:
        delta = ((values - old_values) / scale).clamp(-cfg.clip_v, cfg.clip_v)
        loss = torch.maximum(loss, huber((old_values - returns) / scale + delta))
    return loss.mean()


def _minibatches(data, cfg, *, shuffle=True):
    t, b = data["active"].shape
    length = min(t, cfg.chunk_len)
    device = data["active"].device
    size = math.ceil(t / length) * b
    order = torch.randperm(size, device=device) if shuffle else torch.arange(size, device=device)
    offsets = torch.arange(length, device=device)[:, None]
    for ids in order.split(cfg.minibatch_chunks):
        start, batch = (ids // b) * length, ids % b
        times = start + offsets
        indices = times.clamp_max(t - 1)
        chunk = {k: x[indices, batch] for k, x in data.items() if k != "hidden"}
        chunk["active"] = chunk["active"].bool() & (times < t)
        yield chunk, data["hidden"][start, batch]


@torch.no_grad()
def _rollout_marginal(model, data, cfg):
    """Epoch-start reference using the same recurrent starts and padding as PPO."""
    total, n = None, 0
    for chunk, h0 in _minibatches(data, cfg, shuffle=False):
        valid = chunk["active"] & chunk["mode_dec"].bool()
        if not valid.any():
            continue
        logits = model.forward_mdn(chunk["obs"], h0, chunk["privileged"], chunk["start"])[0]
        probs = logits[valid].float().softmax(-1)
        subtotal = probs.sum(0)
        total = subtotal if total is None else total + subtotal
        n += len(probs)
    return total / n if n else None


def _entropy_balance(logits, logs, comp, decisions, marginal=None):
    # At renewal integrate over the new component. At other ticks it is fixed.
    gaussian = (logs.float() + .5 * math.log(2 * math.pi * math.e)).sum(-1)
    entropy = gaussian.gather(-1, comp.long()[:, None]).squeeze(-1)
    log_pi = logits[decisions].float().log_softmax(-1)
    pi = log_pi.exp()
    if not len(log_pi):
        zero = entropy.new_zeros(())
        return entropy.mean(), zero, zero, pi
    # Continuous entropy cannot drive gate selection.
    entropy[decisions] = (pi.detach() * gaussian[decisions]).sum(-1)
    h_cond = -(pi * log_pi).sum(-1).mean()
    log_mean = log_pi.logsumexp(0) - math.log(len(log_pi))
    balance = math.log(log_pi.size(-1)) + (log_mean.exp() * log_mean).sum()
    if marginal is not None:
        # First-order KL tangent at epoch start. The constant gradient term
        # vanishes on the simplex. Average local gradients by renewal count.
        ref = marginal.detach()
        slope = ref.clamp_min(torch.finfo(ref.dtype).tiny).log() + math.log(ref.numel())
        balance = (pi.mean(0) * slope).sum()
    return entropy.mean(), balance, h_cond, pi.detach()


def _clip(params, limit, device):
    if not any(p.grad is not None for p in params):
        return torch.zeros((), device=device)
    return nn.utils.clip_grad_norm_(params, limit, error_if_nonfinite=True)


def ppo_update_step(model, optimizer, rollout, cfg, normalizer=None):
    """One rollout update. Supply pre-step hidden states and fixed behavior logp.

    Diagnostics are active-sample weighted. KL includes the rejected minibatch,
    grad_norm averages accepted updates only and is measured before clipping.
    """
    if cfg.balance_scope not in ("minibatch", "rollout"):
        raise ValueError("invalid balance_scope")
    if min(cfg.epochs, cfg.chunk_len, cfg.minibatch_chunks) < 1:
        raise ValueError("epochs and chunk sizes must be positive")
    device = next(model.parameters()).device
    keys = "obs privileged hidden start action comp mode_dec logp returns advantages old_values active"
    options = getattr(model, "duration_credit", False)
    if options:
        from .options import option_advantages, option_loss
        keys += " gate_lp old_pi option_target"
        if model.learned_termination:
            keys += " previous eligible terminate term_lp"
    data = {k: torch.as_tensor(rollout[k], device=device).detach() for k in keys.split()}
    mask = data["active"].bool()
    if mask.ndim != 2:
        raise ValueError("expected active [T,B]")
    for key, x in data.items():
        vector = key in ("obs", "privileged", "hidden", "action", "old_pi")
        if x.ndim != 2 + vector or x.shape[:2] != mask.shape:
            raise ValueError(f"invalid rollout shape for {key}")
    if options:
        data["option_adv"] = option_advantages(model, data)
    stats = dict.fromkeys(("policy_loss", "value_loss", "raw_value_mse", "approx_kl",
                           "clip_frac", "entropy"), 0.)
    seen = updates = 0
    critic = list(model.critic.parameters()) if hasattr(model, "critic") else []
    critic_ids = {id(p) for p in critic}
    actor = [p for p in model.parameters() if id(p) not in critic_ids]
    grad_sum = actor_sum = critic_sum = 0.
    # Pool renewal probabilities across chunks, including single-renewal chunks.
    mode_count = 0
    pi_sum = cond_sum = balance_sum = 0.
    stopped = False
    adv = data["advantages"][mask].float()
    if adv.numel() > 1:
        data["advantages"] = (data["advantages"] - adv.mean()) / adv.std(unbiased=False).clamp_min(1e-8)
    scale = 1.
    if normalizer is not None:
        normalizer.update(data["returns"], mask)
        scale = normalizer.std
    twohot = getattr(model, "twohot_critic", False)
    if twohot and cfg.clip_v is not None:
        raise ValueError("Two-Hot CE requires clip_v=None")
    for _ in range(cfg.epochs):
        marginal = _rollout_marginal(model, data, cfg) if cfg.balance_scope == "rollout" else None
        for chunk, h0 in _minibatches(data, cfg):
            active = chunk["active"]
            if not active.any():
                continue
            outputs = model.forward_mdn(chunk["obs"], h0, chunk["privileged"], chunk["start"],
                                        **({"return_bins": True} if twohot else {}))
            logits, mu, logs, values = (x[active] for x in outputs[:4])
            comp = chunk["comp"][active]
            decisions = chunk["mode_dec"][active].bool()
            lp = hierarchical_log_prob(logits, mu, logs, chunk["action"][active], comp, decisions,
                                       mode_loss_scale=1. if options else cfg.mode_loss_scale)
            diff = lp - chunk["logp"][active]
            ratio = diff.exp()
            kl = (diff.expm1() - diff).mean()
            clipped = ratio.clamp(1 - cfg.clip_eps, 1 + cfg.clip_eps)
            a = chunk["advantages"][active]
            policy = -torch.minimum(ratio * a, clipped * a).mean()
            if options:
                policy, diff = option_loss(model, chunk, active, logits, comp, decisions, lp, a, cfg)
                kl = (diff.expm1() - diff).mean()
                ratio = diff.exp()
            target = chunk["returns"][active]
            if twohot:
                value = model.critic[-1].loss(outputs[5], chunk["returns"], active)
            else:
                value = clipped_value_loss(values, chunk["old_values"][active], target, cfg, scale)
            entropy, balance, h_cond, pi = _entropy_balance(logits, logs, comp, decisions, marginal)
            if len(pi):
                mode_count += len(pi)
                pi_sum = pi_sum + pi.sum(0)
                cond_sum += h_cond.detach() * len(pi)
                balance_sum += balance.detach() * len(pi)
            mse = (values.double() - target.double()).square().mean()
            frac = ((ratio - 1).abs() > cfg.clip_eps).float().mean()
            seen += len(lp)
            for key, metric in zip(stats, (policy, value, mse, kl, frac, entropy)):
                stats[key] += metric.detach() * len(lp)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(kl) or (cfg.target_kl is not None and kl > cfg.target_kl):
                stopped = True
                break
            loss = policy + cfg.value_coef * value + cfg.bal_coef * balance - cfg.ent_coef * entropy
            loss = loss + (cfg.cond_ent_penalty - cfg.cat_ent_coef) * h_cond
            loss.backward()
            actor_norm = _clip(actor, cfg.max_grad_norm, device)
            critic_norm = _clip(critic, cfg.critic_max_grad_norm, device)
            optimizer.step()
            actor_sum += actor_norm
            critic_sum += critic_norm
            grad_sum += torch.hypot(actor_norm, critic_norm)
            updates += 1
        if stopped:
            break
    h_cond = float(cond_sum / max(mode_count, 1))
    h_marg = 0.
    if mode_count:
        marginal = pi_sum / mode_count
        h_marg = float(-torch.special.xlogy(marginal, marginal).sum())
    return {**{k: float(v / max(seen, 1)) for k, v in stats.items()},
            "actor_grad_norm": float(actor_sum / max(updates, 1)),
            "critic_grad_norm": float(critic_sum / max(updates, 1)),
            "mode_balance_loss": float(balance_sum / max(mode_count, 1)),
            "mode_mi": max(0., h_marg - h_cond), "h_cond": h_cond, "h_marg": h_marg,
            "grad_norm": float(grad_sum / max(updates, 1)), "early_stopped": stopped,
            "updates": updates, "samples": seen}
