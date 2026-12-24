"""Strictly protocol-derived 24-dim tactical situation vector (zero simulator-truth leakage)."""
from __future__ import annotations

import math
import numpy as np

from rm_rl.continuous_scratch.boundary import localization
from rm_rl.waypoint.protocol27 import FIELD_INDEX, value

BASE_DIM = 334
CANONICAL_OWN_CENTRAL = (5.9, 7.5)
CANONICAL_SUPPLY = (1.4, 13.0)

TACTICAL_FIELDS = (
    # 1. Outpost & Central Security (4)
    "own_outpost_enemy_held",
    "own_outpost_ally_full",
    "ally_covering_central",
    "dist_to_own_central_norm",
    # 2. Match Score & Time Urgency (5)
    "base_hp_diff_norm",
    "control_degree_diff_norm",
    "damage_diff_norm",
    "time_remaining_frac",
    "late_trailing_urgency",
    # 3. Enemy Spatial & Combat Geometry (9)
    "nearest_enemy_dist_norm",
    "range_edge_delta_7m",
    "enemies_within_7m5_frac",
    "enemies_in_own_half_frac",
    "enemy_centroid_x_norm",
    "lowest_enemy_hp_in_9m",
    "nearest_enemy_dx_norm",
    "nearest_enemy_dy_norm",
    "visible_enemy_count_frac",
    # 4. Self Readiness & Mobility Context (6)
    "self_hp_frac",
    "self_ammo_frac",
    "self_heat_margin",
    "self_x_norm",
    "self_y_norm",
    "in_lower_right_corner_pocket",
)

TACTICAL_DIM = len(TACTICAL_FIELDS)
OBS_DIM = BASE_DIM + TACTICAL_DIM  # 358


def extract_tactical_context(obs334: np.ndarray) -> dict:
    """Parse protocol vector `obs[:334]` into structured tactical quantities & 24-dim float32 vector."""
    base = np.asarray(obs334[:BASE_DIM], dtype=np.float32)
    pos = localization(base)
    px, py = (float(pos[0]), float(pos[1])) if pos is not None else (5.9, 7.5)

    # Outpost control flags
    enemy_ctrl = any((value(base, f"ally.outpost.enemy_control_{k}") or 0.0) > 0.5 for k in ("full", "temporary"))
    ally_full = (value(base, "ally.outpost.ally_control_full") or 0.0) > 0.5

    # Check if any alive teammate (1, 3, 4) covers own central highland within 2.5m
    ally_covering = False
    for slot in (1, 3, 4):
        ax, ay, ahp = value(base, f"ally.{slot}.x"), value(base, f"ally.{slot}.y"), value(base, f"ally.{slot}.hp")
        if ax is not None and ay is not None and (ahp is None or ahp > 0.0):
            if math.hypot(ax - CANONICAL_OWN_CENTRAL[0], ay - CANONICAL_OWN_CENTRAL[1]) <= 2.6:
                ally_covering = True
                break

    dist_central = math.hypot(px - CANONICAL_OWN_CENTRAL[0], py - CANONICAL_OWN_CENTRAL[1])

    # Score & urgency
    ally_base = value(base, "ally.base_hp")
    enemy_base = value(base, "enemy.base_hp")
    base_diff = 0.0 if (ally_base is None or enemy_base is None) else np.clip((ally_base - enemy_base) / 3000.0, -1.0, 1.0)

    ally_ctrl_deg = value(base, "ally.control_degree")
    enemy_ctrl_deg = value(base, "enemy.control_degree")
    ctrl_diff = 0.0 if (ally_ctrl_deg is None or enemy_ctrl_deg is None) else np.clip((ally_ctrl_deg - enemy_ctrl_deg) / 500.0, -1.0, 1.0)

    dmg_diff_raw = value(base, "damage_difference")
    dmg_diff = 0.0 if dmg_diff_raw is None else np.clip(dmg_diff_raw / 2500.0, -1.0, 1.0)

    rem_s = value(base, "remaining_s")
    rem_frac = 0.5 if rem_s is None else float(np.clip(rem_s / 420.0, 0.0, 1.0))

    # Composite match advantage estimate from protocol telemetry
    net_adv = 0.45 * base_diff + 0.35 * dmg_diff + (0.35 if ally_full else (-0.45 if enemy_ctrl else 0.0))
    trailing = net_adv < -0.12
    late_trailing = float(trailing and rem_frac < 0.45)

    # Enemy spatial & combat geometry (freshness-filtered <= 4.0s age)
    enemies = []
    for slot in (1, 3, 4, 7):
        ex, ey = value(base, f"enemy.{slot}.x"), value(base, f"enemy.{slot}.y")
        alive = value(base, f"enemy.{slot}.alive")
        age_s = float(base[3 * FIELD_INDEX[f"enemy.{slot}.x"] + 2]) * 5.0
        if ex is not None and ey is not None and alive != 0 and age_s <= 4.0:
            ehp = value(base, f"enemy.{slot}.hp")
            hp_norm = 0.6 if ehp is None else float(np.clip(ehp / 400.0, 0.0, 1.5))
            d = math.hypot(ex - px, ey - py)
            enemies.append((d, float(ex), float(ey), hp_norm, slot, age_s))

    if enemies:
        enemies.sort(key=lambda item: item[0])
        nearest_d, nx, ny, _, nearest_slot, _ = enemies[0]
        nearest_d_norm = min(1.0, nearest_d / 24.0)
        range_edge_delta = float(np.clip((nearest_d - 7.0) / 7.0, -1.0, 1.5))
        within_7m5 = sum(1 for e in enemies if e[0] <= 7.5) / 4.0
        in_own_half = sum(1 for e in enemies if e[1] < 14.0) / len(enemies)
        centroid_x = float(np.mean([e[1] for e in enemies])) / 28.0
        in_9m_hps = [e[3] for e in enemies if e[0] <= 9.5]
        lowest_hp_9m = min(in_9m_hps) if in_9m_hps else 1.0
        ndx = float(np.clip((nx - px) / 14.0, -1.0, 1.0))
        ndy = float(np.clip((ny - py) / 15.0, -1.0, 1.0))
        vis_frac = len(enemies) / 4.0
    else:
        nearest_d = 24.0
        nearest_slot = None
        nearest_d_norm = 1.0
        range_edge_delta = 1.0
        within_7m5 = 0.0
        in_own_half = 0.0
        centroid_x = 0.72  # assume enemy half when none visible
        lowest_hp_9m = 1.0
        ndx, ndy = 0.5, 0.0
        vis_frac = 0.0

    # Self readiness & corner-pocket detector
    hp = value(base, "ally.7.hp")
    max_hp = value(base, "ally.7.max_hp") or 400.0
    hp_frac = 1.0 if hp is None else float(np.clip(hp / max(max_hp, 1.0), 0.0, 1.0))

    ammo = value(base, "ally.7.allowance")
    ammo_frac = 0.5 if ammo is None else float(np.clip(ammo / 300.0, 0.0, 1.0))

    heat = value(base, "ally.7.heat")
    max_heat = value(base, "ally.7.max_heat") or 240.0
    heat_margin = 1.0 if heat is None else float(np.clip(1.0 - heat / max(max_heat, 1.0), 0.0, 1.0))

    in_corner_pocket = float(9.2 <= px <= 13.0 and py <= 3.6)

    vec = np.array(
        [
            float(enemy_ctrl),
            float(ally_full),
            float(ally_covering),
            min(1.0, dist_central / 18.0),
            float(base_diff),
            float(ctrl_diff),
            float(dmg_diff),
            rem_frac,
            late_trailing,
            nearest_d_norm,
            range_edge_delta,
            within_7m5,
            in_own_half,
            centroid_x,
            min(1.0, lowest_hp_9m),
            ndx,
            ndy,
            vis_frac,
            hp_frac,
            ammo_frac,
            heat_margin,
            float(np.clip(px / 28.0, 0.0, 1.0)),
            float(np.clip(py / 15.0, 0.0, 1.0)),
            in_corner_pocket,
        ],
        dtype=np.float32,
    )
    assert vec.shape == (TACTICAL_DIM,)
    return {
        "vector": vec,
        "pos": (px, py),
        "pos_valid": pos is not None,
        "enemy_ctrl": enemy_ctrl,
        "ally_full": ally_full,
        "ally_covering": ally_covering,
        "net_adv": float(net_adv),
        "trailing": trailing,
        "rem_frac": rem_frac,
        "enemies": enemies,
        "nearest_d": nearest_d,
        "nearest_slot": nearest_slot,
        "hp_frac": hp_frac,
        "ammo_frac": ammo_frac,
        "heat_margin": heat_margin,
    }


def build_obs358(obs334: np.ndarray) -> np.ndarray:
    base = np.asarray(obs334[:BASE_DIM], dtype=np.float32)
    ctx = extract_tactical_context(base)
    return np.concatenate([base, ctx["vector"]]).astype(np.float32)
