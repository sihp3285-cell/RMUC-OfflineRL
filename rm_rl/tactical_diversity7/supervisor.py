"""Shared threat-aware segmented long-range retreat helper used by MDN and Ally-Coord controllers."""
from __future__ import annotations

import math
import numpy as np


def choose_segmented_retreat_waypoint(planner, origin: np.ndarray, supply_goal: np.ndarray, enemies: list) -> np.ndarray | None:
    """Compute a threat-aware public-map intermediate transit waypoint when far (>4.5m) from supply.

    Evaluates candidate points along the planned route (~2.8m-4.2m lookahead) plus safe lateral
    offsets, penalizing proximity (<6.8m) to known enemy ground units so long diagonal retreats
    don't walk straight through enemy crossfire or stall on long unguided chords.
    """
    route = planner.route(origin, supply_goal)
    if route is None or len(route) < 2:
        return planner.waypoint(origin, supply_goal, lookahead=3.2)

    accum = 0.0
    anchor = np.asarray(route[-1], dtype=np.float64)
    prev = np.asarray(route[0], dtype=np.float64)
    for pt in route[1:]:
        pt_arr = np.asarray(pt, dtype=np.float64)
        seg = math.dist(prev, pt_arr)
        accum += seg
        prev = pt_arr
        if accum >= 3.4:
            anchor = pt_arr
            break

    candidates = [anchor]
    direction = anchor - np.asarray(origin, dtype=np.float64)
    norm = np.linalg.norm(direction)
    if norm > 0.2:
        perp = np.array([-direction[1] / norm, direction[0] / norm])
        for offset in (-1.1, 1.1, -1.8, 1.8):
            cand = anchor + offset * perp
            if planner.safe.valid(cand):
                candidates.append(cand)

    best_score = float("inf")
    best_pt = None
    for cand in candidates:
        if not planner.safe.valid(cand):
            continue
        sub_route = planner.route(origin, cand)
        if sub_route is None:
            continue
        path_len = sum(math.dist(a, b) for a, b in zip(sub_route[:-1], sub_route[1:]))
        if path_len > 6.0:
            continue
        rem_to_supply = math.dist(cand, supply_goal)
        threat_cost = 0.0
        for _, ex, ey, _, _, _ in enemies:
            ed = math.hypot(cand[0] - ex, cand[1] - ey)
            if ed < 7.2:
                threat_cost += 2.8 * (7.2 - ed)
        score = rem_to_supply + 0.35 * path_len + threat_cost
        if score < best_score:
            best_score = score
            best_pt = cand

    if best_pt is not None:
        return np.asarray(best_pt, dtype=np.float32)
    return planner.waypoint(origin, supply_goal, lookahead=3.0)
