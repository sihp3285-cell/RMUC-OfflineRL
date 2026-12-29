"""Offline CPU replay on one recorded episode. No simulation or optimization."""
from itertools import combinations

import numpy as np
import torch

from rm_rl.tunnel_sentry7.corridor import project_multi_route_goal
from .model import decode_action, load_ally_mdn_ckpt

FLAGS = ("decision_active", "rnn_reset", "chase_active", "mdn_reset")
PAIRS = list(combinations(range(4), 2))


def _validate(s):
    t = s["time_s"].size
    for key, shape in [("time_s", (t,)), ("obs374", (t, 374)), ("origin_xy", (t, 2)),
                       *((flag, (t,)) for flag in FLAGS)]:
        a = s[key]
        dtype = np.bool_ if key in FLAGS else np.float32
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError(f"invalid {key}: expected finite {shape} {dtype}")
    if (np.diff(s["time_s"]) < 0).any():
        raise ValueError("time went backwards within episode")
    if (s["chase_active"] & ~s["decision_active"]).any():
        raise ValueError("chase during inactive decision")


def load_sequence(path):
    with np.load(path, allow_pickle=False) as data:
        s = {k: data[k] for k in ("obs374", "time_s", "origin_xy", *FLAGS)}
    _validate(s)
    return s


def _stats(values):
    if not len(values):
        return None
    lo, mid, hi = np.percentile(values, [10, 50, 90])
    return dict(mean=float(np.mean(values)), median=float(mid), p10=float(lo), p90=float(hi))


def _distances(rows):
    if not rows:
        return None
    xy = np.asarray(rows, dtype=float)
    if xy.shape != (len(rows), 4, 2) or not np.isfinite(xy).all():
        raise ValueError("expected four finite xy points per step")
    pairs = {f"{i}-{j}": np.linalg.norm(xy[:, i] - xy[:, j], axis=1) for i, j in PAIRS}
    return dict(head_mean_xy=xy.mean(0).tolist(), pooled_m=_stats(np.concatenate(list(pairs.values()))),
                pairs_m={k: _stats(v) for k, v in pairs.items()})


def _entropy(p):
    return -(p * np.log(p.clip(min=1e-300))).sum(-1)


@torch.inference_mode()
def diagnose(model, payload, sequence, projector_fn=None):
    """Pass an eval-mode CPU model. Callback receives (origin, raw_goal) in canonical m."""
    s = sequence
    _validate(s)
    if model.training:
        raise ValueError("use model.eval()")
    hold = max(1, int(payload.get("mode_hold_ticks", 6)))
    coord = payload.get("coord_mode", "relative")
    h = torch.zeros(1, model.hidden, dtype=torch.float32)
    ticks = np.zeros(4, dtype=int)
    renewals = np.zeros_like(ticks)
    logits, indices = [], []
    stages = {"raw": [], "geom_wing": [], "geom_deck": []}
    if projector_fn is not None:
        stages["planner_proj"] = []
    left = 0
    for i, obs in enumerate(s["obs374"]):
        if not s["chase_active"][i]:
            left = 0
            continue
        if (not i or not s["chase_active"][i-1] or s["mdn_reset"][i] or s["rnn_reset"][i]):
            h.zero_()
            left = 0
        starts = torch.tensor([[float(s["rnn_reset"][i])]], dtype=torch.float32)
        pi, mu, _, _, h = model.forward_mdn(torch.tensor(obs)[None, None], h, starts=starts)
        scores = pi[0, 0].double().numpy()
        if scores.shape != (4,) or not np.isfinite(scores).all():
            raise ValueError("expected four finite gate logits")
        from .options import early_stop
        if not left or early_stop(model, torch.as_tensor(obs), mode, left, hold):
            mode = int(scores.argmax())
            renewals[mode] += 1
            indices.append(len(stages["raw"]))
            logits.append(scores.copy())
            left = hold
        left -= 1
        ticks[mode] += 1
        origin = s["origin_xy"][i]
        raw = decode_action(mu[0, 0].numpy(), obs[:334], coord)
        stages["raw"].append(raw)
        for key, deck in (("geom_wing", False), ("geom_deck", True)):
            stages[key].append([project_multi_route_goal(origin, g, None, keep_central_deck=deck)
                                for g in raw])
        if projector_fn is not None:
            stages["planner_proj"].append([np.array(projector_fn(origin.copy(), g.copy()), copy=True)
                                           for g in raw])
    cond = marg = mi = gap = None
    if logits:
        z = np.stack(logits)
        order = np.sort(z, axis=1)
        gap = _stats(order[:, -1] - order[:, -2])
        p = np.exp(z - z.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        cond = float(_entropy(p).mean())
        marg = float(_entropy(p.mean(0)))
        mi = marg - cond
    return dict(mode_hold_ticks=hold, coord_mode=coord, renewal_mode_counts=renewals.tolist(),
                comp_tick_counts={f"mode_{j}": int(n) for j, n in enumerate(ticks)},
                top12_logit_gap=gap, h_cond=cond, h_marg=marg, mode_mi=mi,
                renewal_distances={k: _distances([rows[i] for i in indices]) for k, rows in stages.items()},
                tick_distances={k: _distances(rows) for k, rows in stages.items()})


def diagnose_checkpoint(ckpt, npz, projector_fn=None):
    return diagnose(*load_ally_mdn_ckpt(ckpt, device="cpu"), load_sequence(npz), projector_fn)
