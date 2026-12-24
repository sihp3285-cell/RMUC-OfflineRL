"""Single-frame features plus optional per-episode, monotonic telemetry."""
import math
import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.tactical_diversity7.features import extract_tactical_context
from rm_rl.waypoint.protocol27 import FIELD_INDEX, value

COORD_FIELDS = (
    "peer_alive_frac", "peer_mean_hp_frac", "peer_front_x_norm",
    "peer_centroid_x_norm", "peer_centroid_y_norm", "peer_advancing_count_frac",
    "self_minus_peer_front_x", "nearest_peer_dist_norm", "local_peer_count_8m",
    "local_force_balance", "cross_angle_sin", "lane_complement_score",
    "hp_drop_rate_ema", "local_dwell_s_norm", "pocket_dwell_pressure",
    "forward_sync_window",
)
OBS_DIM_374 = 334 + 24 + len(COORD_FIELDS)
PEERS = (1, 3, 4)
MAX_AGE = 4. / 5.  # protocol ages are in units of five seconds


def _base(obs):
    base = np.asarray(obs, dtype=np.float32)
    if base.shape != (334,):
        raise ValueError("expected one 334-vector")
    if not np.isfinite(base).all():
        base = base.copy()
        triples = base[:3 * len(FIELD_INDEX)].reshape(-1, 3)
        triples[~np.isfinite(triples).all(1)] = (0, 0, 1)
        np.nan_to_num(base, copy=False, posinf=0, neginf=0)
    return base


def _fresh(base, key):
    if base[3 * FIELD_INDEX[key] + 2] <= np.float32(MAX_AGE):
        return value(base, key)
    return None


class SpatialTelemetryTracker:
    """One instance per episode. EMA time constant 3s, full scale 100 HP/s."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last_t = self.last_hp = self.anchor = self.since = None
        self.hp_drop_rate_ema = self.local_dwell_s = 0.

    def update(self, obs334, now):
        if now is None or not math.isfinite(now) or (self.last_t is not None and now < self.last_t):
            raise ValueError("tracker requires monotonic finite now")
        base = _base(obs334)
        pos = localization(base)
        hp = _fresh(base, "ally.7.hp")
        if self.last_t is not None and now > self.last_t:
            dt = now - self.last_t
            rate = 0. if self.last_hp is None or hp is None else (self.last_hp - hp) / dt
            self.hp_drop_rate_ema += -math.expm1(-dt / 3) * (
                min(1., max(0., rate / 100)) - self.hp_drop_rate_ema)
        if pos is None or self.anchor is None or math.dist(pos, self.anchor) > 2.5:
            self.anchor, self.since = pos, now
        self.local_dwell_s = now - self.since
        self.last_t, self.last_hp = now, hp
        return self.hp_drop_rate_ema, self.local_dwell_s


def extract_coord_context(obs334, tracker=None, now=None):
    """Alive counts require fresh positive HP. Geometry also requires fresh XY."""
    base = _base(obs334)
    ctx = extract_tactical_context(base)
    x, y = ctx["pos"]
    located = ctx["pos_valid"]
    hp_fracs, peers = [], []
    for slot in PEERS:
        prefix = f"ally.{slot}."
        hp = _fresh(base, prefix + "hp")
        if hp is None or hp <= 0:
            continue
        hp_fracs.append(min(hp / 400., 1.))
        px, py = (_fresh(base, prefix + axis) for axis in "xy")
        if px is not None and py is not None:
            peers.append((math.hypot(x - px, y - py) if located else math.inf, px, py))
    n = len(peers)
    front = max((p[1] for p in peers), default=0.)
    cx = sum(p[1] for p in peers) / max(n, 1)
    cy = sum(p[2] for p in peers) / max(n, 1)
    nearest, ax, ay = min(peers, default=(20., 0., 0.))
    if not located:
        nearest = 20.
    foes = ctx["enemies"]
    balance = (1 + sum(p[0] <= 9 for p in peers) - sum(f[0] <= 9 for f in foes)) / 4 if located else 0.
    angle = 0.
    if located and peers and foes:
        d, tx, ty = foes[0][:3]
        denom = d * math.hypot(ax - tx, ay - ty)
        if denom > 1e-8:
            angle = min(1., abs((x - tx) * (ay - ty) - (y - ty) * (ax - tx)) / denom)
    rate, dwell = tracker.update(base, now) if tracker is not None else (0., 0.)
    norm = min(dwell / 20., 1.)
    pocket = located and 9 <= x <= 13.5 and y <= 5
    sync = 0.
    if located and n >= 2 and _fresh(base, "ally.7.hp") is not None:
        # Soft transition around each threshold, with a hard missing-data gate.
        ramps = np.clip([.5 + (front - 12.5) / 2, .5 + (ctx["hp_frac"] - .5) / .2,
                         .5 + (balance + .25) / .5], 0., 1.)
        sync = float(np.prod(ramps))
    vals = (
        len(hp_fracs) / 3, sum(hp_fracs) / max(len(hp_fracs), 1), front / 28,
        cx / 28, cy / 15, sum(p[1] >= 13.5 for p in peers) / 3,
        np.clip((x - front) / 14, -1, 1) if located and n else 0.,
        min(nearest / 20, 1.), sum(p[0] <= 8.5 for p in peers) / 3,
        balance, angle, min(abs(y - cy) / 10, 1.) if located and n else 0.,
        rate, norm, float(pocket) * norm * (.5 + rate), sync,
    )
    return {**dict(zip(COORD_FIELDS, vals, strict=True)), "vector": np.asarray(vals, np.float32),
            "tactical_vector": ctx["vector"], "pos": ctx["pos"], "pos_valid": located,
            "x": x, "y": y, "peer_front_x": front, "nearest_peer_dist": nearest,
            "local_dwell_s": dwell, "in_lower_right_pocket": pocket}


def build_obs374(obs334, tracker=None, now=None):
    base = _base(obs334)
    ctx = extract_coord_context(base, tracker, now)
    return np.concatenate((base, ctx["tactical_vector"], ctx["vector"]))
