"""Optional high-level credit and bounded, learned renewal for the MDN gate."""
import numpy as np
import torch
from torch.nn import functional as F


def option_targets(batch, bootstrap, gamma):
    """Discount to next renewal or rollout cut. Truncation bootstrap is in reward."""
    values = batch["value"]
    result = np.zeros_like(values)
    tail = np.asarray(bootstrap)
    for t in reversed(range(len(values))):
        if t + 1 < len(values):
            stop = (batch["start"][t+1] > 0) | (batch["active"][t+1] == 0)
            tail = np.where(stop, 0., np.where(batch["mode_dec"][t+1] > 0, values[t+1], tail))
        tail = batch["reward"][t] + gamma * np.where(batch["done"][t] > 0, 0., tail)
        result[t] = np.where(batch["active"][t] > 0, tail, 0.)
    return result


def termination_logits(model, obs, previous):
    return model.termination(obs.detach()).gather(-1, previous.long().unsqueeze(-1)).squeeze(-1)


def early_stop(model, obs, previous, left, hold):
    if not getattr(model, "learned_termination", False) or not 0 < left <= hold - 3:
        return False
    return bool(model.termination(obs.reshape(-1, 374))[0, previous] >= 0)


def option_loss(model, chunk, active, logits, comp, decisions, lp, adv, cfg):
    """Separate clipped ratios for coordinate, renewal and termination decisions."""
    def surrogate(diff, advantage):
        ratio = diff.exp()
        return -torch.minimum(ratio * advantage,
                              ratio.clamp(1-cfg.clip_eps, 1+cfg.clip_eps) * advantage).mean()

    def field(name):
        return chunk[name][active]

    old_gate = field("gate_lp")
    gate = logits.log_softmax(-1).gather(-1, comp.long()[:, None]).squeeze(-1)
    gd = (gate - old_gate).masked_fill(~decisions, 0.)
    coord = lp - gate.masked_fill(~decisions, 0.) - (field("logp") - old_gate.masked_fill(~decisions, 0.))
    loss = surrogate(coord, adv)
    obs = field("obs")
    if decisions.any():
        loss = loss + cfg.mode_loss_scale * surrogate(gd[decisions], field("option_adv")[decisions])
        if model.option_value:
            q = model.option_q(obs[decisions]).gather(-1, comp[decisions].long()[:, None]).squeeze(-1)
            loss = loss + cfg.value_coef * F.smooth_l1_loss(q, field("option_target")[decisions])
    joint = coord + gd
    if model.learned_termination:
        eligible = field("eligible").bool()
        if eligible.any():
            beta = termination_logits(model, obs, field("previous"))
            logp = -F.binary_cross_entropy_with_logits(beta, field("terminate"), reduction="none")
            td = (logp - field("term_lp")).masked_fill(~eligible, 0.)
            loss = loss + surrogate(td[eligible], adv[eligible])
            joint = joint + td
    return loss, joint


@torch.no_grad()
def option_advantages(model, data):
    mask = data["mode_dec"].bool() & data["active"].bool()
    estimate = data["option_target"] - data["old_values"]
    if model.option_value:
        q = model.option_q(data["obs"])
        chosen = q.gather(-1, data["comp"].long()[..., None]).squeeze(-1)
        centered = chosen - (data["old_pi"] * q).sum(-1)
        # Fixed behavior estimates; never supervise unselected heads as zero.
        estimate = .5 * (estimate + centered)
    if mask.sum() > 1:
        selected = estimate[mask]
        estimate = (estimate - selected.mean()) / selected.std(unbiased=False).clamp_min(1e-8)
    return estimate.masked_fill(~mask, 0.)
