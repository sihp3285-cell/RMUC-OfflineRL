"""Decision-level trace diagnostics: situational positioning, spatial entropy, OOD gap, and stress slices."""
from __future__ import annotations

from collections import Counter
import gzip
import json
import math
from pathlib import Path
from statistics import fmean, median
from typing import Any
import numpy as np

# Canonical own supply zone & central defense anchors (from Red's canonical 28x15 perspective)
CANONICAL_SUPPLY = (1.4, 13.0)
CANONICAL_OWN_CENTRAL = (5.9, 7.5)


def _canonical_point(xy: list[float] | tuple[float, float], side: str) -> tuple[float, float]:
    x, y = float(xy[0]), float(xy[1])
    return (x, y) if side == "red" else (28.0 - x, 15.0 - y)


def _shannon_entropy_bits(counts: Counter) -> float:
    total = sum(counts.values())
    if total <= 0:
        return 0.0
    ent = 0.0
    for c in counts.values():
        if c > 0:
            p = c / total
            ent -= p * math.log2(p)
    return float(ent)


def _situation_label(row: dict[str, Any], side: str) -> str:
    """Classify each 1Hz tick into 'leading', 'even', or 'trailing' from match state."""
    na = row.get("native_audit") or {}
    own_base = float(na.get("own_base_hp", 5000.0))
    enemy_base = float(na.get("enemy_base_hp", 5000.0))
    gt = row.get("ground_truth_for_audit") or []
    own_hp = sum(float(r.get("hp", 0.0)) for r in gt if r.get("team") == side and r.get("alive") and int(r.get("slot", 0)) != 6)
    foe_hp = sum(float(r.get("hp", 0.0)) for r in gt if r.get("team") != side and r.get("alive") and int(r.get("slot", 0)) != 6)

    outpost = row.get("outpost") or {}
    ctrl = outpost.get("controller")
    ctrl_bonus = 220.0 if ctrl == side else (-220.0 if ctrl not in (None, "neutral", side) else 0.0)
    score = (own_hp - foe_hp) + 0.4 * (own_base - enemy_base) + ctrl_bonus
    if score > 220.0:
        return "leading"
    if score < -220.0:
        return "trailing"
    return "even"


def analyze_match_trace(trace_gz_path: Path, side: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Compute fine-grained decision diagnostics from a single 420s `trace.jsonl.gz`."""
    with gzip.open(trace_gz_path, "rt", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]

    pos_cells: Counter = Counter()
    goal_cells: Counter = Counter()
    situations: dict[str, list[tuple[float, float | None]]] = {"leading": [], "even": [], "trailing": []}
    trajectory_xy: list[list[float]] = []
    goal_xy: list[list[float]] = []

    alive_ticks = 0
    firing_ticks = 0
    focus_fire_ticks = 0
    idle_camping_ticks = 0
    midline_pos_ticks = 0
    midline_goal_ticks = 0
    own_half_camp_ticks = 0

    recovery_entry_distances: list[float] = []
    prev_mode = None

    outpost_loss_start: float | None = None
    outpost_response_times: list[float] = []
    responded_current_loss = False

    mode_counts: Counter = Counter()
    source_counts: Counter = Counter()

    for r in rows:
        t = float(r.get("time", 0.0))
        alive = bool(r.get("alive", False))
        pos = r.get("position")
        goal = r.get("goal")
        dec = r.get("decision") or {}
        sup = dec.get("supervision") or {}
        mode = str(dec.get("mode", "unknown"))
        src = str(sup.get("action_source", "unknown"))
        mode_counts[mode] += 1
        source_counts[src] += 1

        if not alive or pos is None:
            prev_mode = mode
            continue

        alive_ticks += 1
        # `position` and `goal` in trace.jsonl.gz are already canonical (0..28, 0..15)
        px, py = float(pos[0]), float(pos[1])
        trajectory_xy.append([round(px, 3), round(py, 3)])
        pos_cells[(int(min(max(px, 0.0), 27.99)), int(min(max(py, 0.0), 14.99)))] += 1

        gx: float | None = None
        if goal is not None:
            gx, gy = float(goal[0]), float(goal[1])
            goal_xy.append([round(gx, 3), round(gy, 3)])
            goal_cells[(int(min(max(gx, 0.0), 27.99)), int(min(max(gy, 0.0), 14.99)))] += 1
            if gx > 14.0:
                midline_goal_ticks += 1

        if px > 14.0:
            midline_pos_ticks += 1
        if px < 10.0:
            own_half_camp_ticks += 1

        sit = _situation_label(r, side)
        situations[sit].append((px, gx))

        na = r.get("native_audit") or {}
        if na.get("fire"):
            firing_ticks += 1

        # Enemy proximity from ground_truth_for_audit (world coords -> convert to canonical)
        gt = r.get("ground_truth_for_audit") or []
        close_75 = 0
        close_95 = 0
        for ent in gt:
            if ent.get("team") != side and ent.get("alive") and int(ent.get("slot", 0)) != 6 and "xy" in ent:
                ex, ey = _canonical_point(ent["xy"], side)
                d = math.hypot(ex - px, ey - py)
                if d <= 7.5:
                    close_75 += 1
                if d <= 9.5:
                    close_95 += 1
        if close_75 >= 2:
            focus_fire_ticks += 1
        if px < 11.0 and close_95 == 0 and mode != "recovery" and float(r.get("hp", 400.0)) >= 240.0:
            idle_camping_ticks += 1

        # Recovery trigger distance audit
        if mode == "recovery" and prev_mode != "recovery":
            recovery_entry_distances.append(round(math.hypot(px - CANONICAL_SUPPLY[0], py - CANONICAL_SUPPLY[1]), 3))
        prev_mode = mode

        # Outpost threat response latency
        outpost = r.get("outpost") or {}
        enemy_holds = outpost.get("controller") not in (None, "neutral", side)
        if enemy_holds:
            if outpost_loss_start is None:
                outpost_loss_start = t
                responded_current_loss = False
            if not responded_current_loss:
                near_def = math.hypot(px - CANONICAL_OWN_CENTRAL[0], py - CANONICAL_OWN_CENTRAL[1]) <= 3.2
                goal_def = goal is not None and math.hypot(goal[0] - CANONICAL_OWN_CENTRAL[0], goal[1] - CANONICAL_OWN_CENTRAL[1]) <= 2.8
                if near_def or goal_def:
                    outpost_response_times.append(round(t - outpost_loss_start, 2))
                    responded_current_loss = True
        else:
            outpost_loss_start = None
            responded_current_loss = False

    sit_summary = {}
    for s_name, pairs in situations.items():
        if not pairs:
            sit_summary[s_name] = {
                "ticks": 0,
                "pos_x_mean": None,
                "pos_x_p90": None,
                "goal_x_mean": None,
                "cross_midline_frac": 0.0,
                "own_half_camp_frac": 0.0,
            }
        else:
            pxs = [p[0] for p in pairs]
            gxs = [p[1] for p in pairs if p[1] is not None]
            sit_summary[s_name] = {
                "ticks": len(pairs),
                "pos_x_mean": round(float(fmean(pxs)), 3),
                "pos_x_p90": round(float(np.percentile(pxs, 90)), 3),
                "goal_x_mean": round(float(fmean(gxs)), 3) if gxs else None,
                "cross_midline_frac": round(sum(x > 14.0 for x in pxs) / len(pxs), 4),
                "own_half_camp_frac": round(sum(x < 10.0 for x in pxs) / len(pxs), 4),
            }

    all_px = [p[0] for p in trajectory_xy]
    all_gx = [g[0] for g in goal_xy]
    denom = max(alive_ticks, 1)

    return {
        "alive_ticks": alive_ticks,
        "spatial_entropy_bits": round(_shannon_entropy_bits(pos_cells), 3),
        "goal_entropy_bits": round(_shannon_entropy_bits(goal_cells), 3),
        "visited_metre_cells": len(pos_cells),
        "pos_x_mean": round(float(fmean(all_px)), 3) if all_px else 0.0,
        "pos_x_max": round(float(max(all_px)), 3) if all_px else 0.0,
        "goal_x_max": round(float(max(all_gx)), 3) if all_gx else 0.0,
        "midline_pos_frac": round(midline_pos_ticks / denom, 4),
        "midline_goal_frac": round(midline_goal_ticks / max(len(goal_xy), 1), 4),
        "own_half_camp_frac": round(own_half_camp_ticks / denom, 4),
        "idle_camping_frac": round(idle_camping_ticks / denom, 4),
        "firing_duty_frac": round(firing_ticks / denom, 4),
        "focus_fire_ticks": focus_fire_ticks,
        "focus_fire_frac": round(focus_fire_ticks / denom, 4),
        "recovery_entry_count": len(recovery_entry_distances),
        "recovery_entry_distances_m": recovery_entry_distances,
        "recovery_entry_median_m": round(float(median(recovery_entry_distances)), 3) if recovery_entry_distances else None,
        "outpost_response_mean_s": round(float(fmean(outpost_response_times)), 2) if outpost_response_times else None,
        "situational": sit_summary,
        "mode_counts": dict(mode_counts),
        "action_source_counts": dict(source_counts),
        "trajectory_xy": trajectory_xy,
        "goal_xy": goal_xy,
        "win": float(metrics.get("win", 0.0)),
        "damage_dealt": float(metrics.get("damage_dealt", 0.0)),
        "alive_time_s": float(metrics.get("alive_time_s", 0.0)),
        "deaths": int(metrics.get("deaths", 0)),
        "enemy_control_fraction": float(metrics.get("enemy_control_fraction", 0.0)),
        "recovery_needs": int(metrics.get("recovery_needs", 0)),
        "recovery_successes": int(metrics.get("recovery_successes", 0)),
        "stuck_cmd_s": float(metrics.get("stuck_cmd_s", 0.0)),
    }


def summarize_suite(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate match-level realism diagnostics into suite KPIs and 6-axis capability radar scores."""
    n = len(records)
    if n == 0:
        return {}
    total_damage = sum(r["diagnostics"]["damage_dealt"] for r in records)
    total_alive_min = sum(r["diagnostics"]["alive_time_s"] for r in records) / 60.0
    pooled_dpm = total_damage / max(total_alive_min, 1e-6)
    win_rate = fmean(r["diagnostics"]["win"] for r in records)
    mean_damage = fmean(r["diagnostics"]["damage_dealt"] for r in records)
    mean_deaths = fmean(r["diagnostics"]["deaths"] for r in records)
    mean_enemy_ctrl = fmean(r["diagnostics"]["enemy_control_fraction"] for r in records)
    mean_entropy = fmean(r["diagnostics"]["spatial_entropy_bits"] for r in records)
    mean_camp = fmean(r["diagnostics"]["own_half_camp_frac"] for r in records)
    mean_idle = fmean(r["diagnostics"]["idle_camping_frac"] for r in records)
    mean_midline = fmean(r["diagnostics"]["midline_pos_frac"] for r in records)
    mean_stuck = fmean(r["diagnostics"]["stuck_cmd_s"] for r in records)

    rec_needs = sum(r["diagnostics"]["recovery_needs"] for r in records)
    rec_succ = sum(r["diagnostics"]["recovery_successes"] for r in records)
    rec_rate = (rec_succ / rec_needs) if rec_needs > 0 else 1.0
    all_rec_dists = [d for r in records for d in r["diagnostics"]["recovery_entry_distances_m"]]

    # Aggregate situational X-depth across all ticks in the suite
    sit_agg = {}
    for s_key in ("leading", "even", "trailing"):
        ticks = sum(r["diagnostics"]["situational"][s_key]["ticks"] for r in records)
        weighted_x = sum(
            (r["diagnostics"]["situational"][s_key]["pos_x_mean"] or 0.0)
            * r["diagnostics"]["situational"][s_key]["ticks"]
            for r in records
        )
        weighted_gx = sum(
            (r["diagnostics"]["situational"][s_key]["goal_x_mean"] or 0.0)
            * r["diagnostics"]["situational"][s_key]["ticks"]
            for r in records
            if r["diagnostics"]["situational"][s_key]["goal_x_mean"] is not None
        )
        sit_agg[s_key] = {
            "total_ticks": ticks,
            "pos_x_mean": round(weighted_x / ticks, 3) if ticks > 0 else None,
            "goal_x_mean": round(weighted_gx / ticks, 3) if ticks > 0 else None,
        }

    # 6-Axis Capability Scores (0..100 normalized for intuitive comparison)
    trailing_x = sit_agg["trailing"]["pos_x_mean"] or 7.0
    leading_x = sit_agg["leading"]["pos_x_mean"] or 7.0
    proactive_adapt = min(100.0, max(0.0, 50.0 * (1.0 - mean_idle * 2.0) + 50.0 * min(1.0, max(0.0, trailing_x - 6.0) / 8.0)))
    radar_scores = {
        "胜率表现 (Win Rate)": round(100.0 * win_rate, 1),
        "存活火力 (Firepower)": round(min(100.0, 100.0 * pooled_dpm / 480.0), 1),
        "生存韧性 (Survival)": round(max(0.0, 100.0 * (1.0 - mean_deaths / 4.0)), 1),
        "阵地控制 (Outpost Ctrl)": round(100.0 * (1.0 - mean_enemy_ctrl), 1),
        "空间机动熵 (Spatial Agility)": round(min(100.0, 100.0 * mean_entropy / 5.5), 1),
        "逆风主动性 (Proactive Play)": round(proactive_adapt, 1),
    }

    return {
        "n_games": n,
        "win_rate": round(float(win_rate), 4),
        "wins": round(sum(r["diagnostics"]["win"] for r in records), 1),
        "mean_damage": round(float(mean_damage), 1),
        "pooled_damage_per_alive_min": round(float(pooled_dpm), 1),
        "mean_deaths": round(float(mean_deaths), 2),
        "total_deaths": int(sum(r["diagnostics"]["deaths"] for r in records)),
        "mean_enemy_control_fraction": round(float(mean_enemy_ctrl), 4),
        "mean_spatial_entropy_bits": round(float(mean_entropy), 3),
        "mean_own_half_camp_frac": round(float(mean_camp), 4),
        "mean_idle_camping_frac": round(float(mean_idle), 4),
        "mean_midline_cross_frac": round(float(mean_midline), 4),
        "mean_stuck_cmd_s": round(float(mean_stuck), 2),
        "recovery_needs": rec_needs,
        "recovery_successes": rec_succ,
        "recovery_success_rate": round(float(rec_rate), 4),
        "recovery_trigger_median_dist_m": round(float(median(all_rec_dists)), 2) if all_rec_dists else None,
        "situational_x_depth": sit_agg,
        "situational_delta_trailing_minus_leading_m": round(float(trailing_x - leading_x), 3),
        "radar_scores_0_100": radar_scores,
    }
