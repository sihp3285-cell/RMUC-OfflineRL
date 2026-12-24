"""Standalone reward terms and sample-weighted spatial statistics."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class CoordShapingConfig:
    w_sync_advance: float = 1.
    w_isolated_loss: float = 1.
    w_dwell_decay: float = 1.
    w_cross_angle: float = .1
    grace_s: float = 10.
    progress_m: float = .5


def compute_coordination_shaping(prev_ctx, curr_ctx, delta_output, delta_hp_loss, cfg):
    c = curr_ctx
    x = c["x"]
    output, loss = max(0., delta_output), max(0., delta_hp_loss)
    located = c.get("pos_valid", True)
    balance = c["local_force_balance"]
    sync = located and x >= 13.5 and (c["peer_front_x"] >= 12 or balance >= 0)
    isolated = located and balance < -.25 and c["nearest_peer_dist"] > 9
    dwell = max(0., c["local_dwell_s"] - cfg.grace_s)
    stalled = loss > 0 or x - prev_ctx["x"] < cfg.progress_m
    cross = located and c["peer_alive_frac"] > 0 and c["cross_angle_sin"] >= .45
    parts = {
        "r_sync_advance": cfg.w_sync_advance * output if sync else 0.,
        "r_isolated_loss": -cfg.w_isolated_loss * loss if isolated else 0.,
        "r_dwell_decay": -cfg.w_dwell_decay * dwell if located and stalled else 0.,
        "r_cross_angle": cfg.w_cross_angle * output if cross else 0.,
    }
    return float(sum(parts.values())), parts


def compute_spatial_diversity_metrics(trajectories: list[np.ndarray]) -> dict[str, float]:
    """Percentages in [0,100] over finite XY samples. Midline belongs to own half."""
    tracks = []
    for track in trajectories:
        a = np.asarray(track, dtype=float)
        if not a.size:
            continue
        if a.ndim != 2 or a.shape[1] != 2:
            raise ValueError("expected [N,2] trajectories")
        tracks.append(a[np.isfinite(a).all(axis=1)])
    points = np.concatenate(tracks) if tracks else np.empty((0, 2))
    x, y = points.T
    masks = dict(own_half_pct=x <= 14, enemy_half_pct=x > 14, deep_enemy_pct=x >= 17,
                 pocket_pct=(9 <= x) & (x <= 13.5) & (y <= 5), lane_lo_pct=y < 5,
                 lane_mid_pct=(5 <= y) & (y < 8.5), lane_up_pct=y >= 8.5)
    result = {k: float(mask.sum() * 100 / max(len(x), 1)) for k, mask in masks.items()}
    _, counts = np.unique(np.floor(points / 2), axis=0, return_counts=True)
    probs = counts / max(len(x), 1)
    return dict(result, p90_x=float(np.percentile(x, 90)) if len(x) else 0.,
                spatial_entropy_bits=float(-probs @ np.log2(probs)))
