"""Strategic weights, online OpponentMemory updates, and causal-calibrated 5-candidate generator."""
from __future__ import annotations

import math
import numpy as np

from rm_rl.tactical_diversity7.features import CANONICAL_OWN_CENTRAL, extract_tactical_context

from .memory import DecisionMemory
from .types import Candidate, PreemptEvent, StrategicWeights

ANCHOR_XY = np.asarray([11.2, 2.2], dtype=np.float32)
CENTRAL_XY = np.asarray(CANONICAL_OWN_CENTRAL, dtype=np.float32)


def compute_strategic_weights(tctx: dict, opp_summary: dict, link_deg: float) -> StrategicWeights:
    trailing = bool(tctx.get("trailing", False))
    leading = bool((not trailing) and (not tctx.get("enemy_ctrl", False)))
    w_fire = 1.15 if (leading or opp_summary["corridor_feed_rate"] >= 0.25) else 1.0
    w_outpost = 1.35 if (tctx["enemy_ctrl"] or link_deg >= 0.30) else 0.95
    w_surv = 1.25 if (tctx["hp_frac"] < 0.60 or opp_summary["close_pack_rate"] >= 0.25) else 1.0
    w_break = 1.40 if (trailing or opp_summary["deep_turtle_rate"] >= 0.40) else 0.85
    return StrategicWeights(w_fire, w_outpost, w_surv, w_break)


def depth_hp_threshold(origin, base, deep_x_m=16., deep_hp_enter=None):
    """Optional entry threshold. Existing demand retains its own exit hysteresis."""
    if deep_hp_enter is None or origin is None or origin[0] < deep_x_m:
        return base
    return max(base, deep_hp_enter)


def build_candidates_and_events(
    obs334: np.ndarray,
    now: float,
    origin: np.ndarray | None,
    planner,
    memory: DecisionMemory,
    *,
    link_degraded_ema: float,
    idle_no_enemy_s: float,
    demand_active: bool,
    enable_opponent_memory: bool = True,
    coord_ctx: dict | None = None,
    strict_rusher_guard: bool = False,
    unified_guard: bool = False,
    forward_core_mode: bool = False,
    include_legacy_mdn: bool = True,
    include_central_lock: bool = True,
    highland_evade_mode: bool | str = False,
) -> tuple[StrategicWeights, list[Candidate], list[PreemptEvent]]:
    """Build complete candidate snapshot & urgent preemption events from pure protocol obs334."""
    tctx = extract_tactical_context(obs334)
    enemies = tctx["enemies"]  # list of (dist, ex, ey, slot)
    for e in enemies:
        memory.env.observe(int(e[3]), (float(e[1]), float(e[2])), now)

    corridor_feed = any(e[1] <= 13.8 and e[2] <= 6.8 for e in enemies)
    deep_turtle = (not enemies) or all(e[1] >= 14.6 for e in enemies)
    close_pack = sum(1 for e in enemies if e[0] <= 7.5) >= 2
    if enable_opponent_memory:
        memory.opponent.observe(corridor_feed, deep_turtle, close_pack)
        opp_sum = memory.opponent.summary()
    else:
        opp_sum = {"corridor_feed_rate": 0.0, "deep_turtle_rate": 0.0, "close_pack_rate": 0.0}

    weights = compute_strategic_weights(tctx, opp_sum, link_degraded_ema)
    hp = float(tctx["hp_frac"])
    enemy_ctrl = bool(tctx["enemy_ctrl"])
    ally_cov = bool(tctx["ally_covering"])
    n_close_7m = sum(1 for e in enemies if e[0] <= 7.2)

    # Distance & ETA helpers (approximate transit speed ~2.1 m/s)
    d_anchor = float(math.dist(origin, ANCHOR_XY)) if origin is not None else 4.0
    d_central = float(math.dist(origin, CENTRAL_XY)) if origin is not None else 5.0
    eta_anchor = d_anchor / 2.1
    eta_central = d_central / 2.1
    central_route_ok = True
    if origin is not None and planner is not None:
        try:
            central_route_ok = planner.route(origin, CENTRAL_XY) is not None
        except Exception:
            central_route_ok = True

    # 1. Primary Incumbent: HoldAnchor8192 (frozen 513-DPM turret anchor)
    # Causal Law 1: On corridor rushers (`hunter`), leaving is strictly negative Δ -> reward staying high!
    anchor_r = 74.0 * weights.w_firepower
    if n_close_7m >= 1 and link_degraded_ema < 0.30:
        anchor_r += 16.0  # Active 7m gunfight on clean link -> stay locked on 513 DPM!
    if opp_sum["corridor_feed_rate"] >= 0.25 and link_degraded_ema < 0.30:
        anchor_r += 14.0  # Opponent repeatedly feeds corridor (e.g., hunter)
    # Discount anchor when truly countered: Sim2Real degraded adversity, deep turtle stalemate,
    # heavy pocket pressure (`ally_coord7` telemetry), OR open ally-synchronized push window!
    if link_degraded_ema >= 0.30 and enemy_ctrl:
        anchor_r -= 24.0
    if idle_no_enemy_s >= 9.0 and deep_turtle and n_close_7m == 0:
        anchor_r -= 22.0
    if coord_ctx is not None:
        if forward_core_mode:
            # Forward-Core Mode: proactively press across midline whenever healthy & not defending a lost outpost or 2v1 close pack!
            if not enemy_ctrl and hp >= 0.48 and not close_pack:
                anchor_r -= 28.0
            if highland_evade_mode == "ambush_only":
                if (
                    n_close_7m == 0
                    and not close_pack
                    and (
                        (float(coord_ctx.get("hp_drop_rate_ema", 0.0)) >= 0.22 and hp <= 0.75)
                        or (now >= 40.0 and idle_no_enemy_s >= 10.0 and deep_turtle)
                    )
                ):
                    anchor_r -= 24.0
            else:
                if bool(coord_ctx.get("in_lower_right_pocket")) and float(coord_ctx.get("local_dwell_s", 0.0)) >= 4.0:
                    anchor_r -= 22.0
                if highland_evade_mode == "ambush":
                    if (
                        n_close_7m == 0
                        and not close_pack
                        and (
                            (float(coord_ctx.get("hp_drop_rate_ema", 0.0)) >= 0.20 and hp <= 0.80)
                            or float(coord_ctx.get("local_dwell_s", 0.0)) >= 5.0
                            or (idle_no_enemy_s >= 7.0 and deep_turtle)
                        )
                    ):
                        anchor_r -= 24.0
                elif highland_evade_mode and (
                    (enemy_ctrl and hp >= 0.48 and not close_pack and n_close_7m == 0)
                    or (float(coord_ctx.get("hp_drop_rate_ema", 0.0)) >= 0.22 and hp <= 0.78 and n_close_7m == 0)
                ):
                    anchor_r -= 24.0
        elif strict_rusher_guard:
            # v3 Precision Guard: NEVER discount anchor during active 7m winning gunfights!
            if bool(coord_ctx.get("in_lower_right_pocket")) and float(coord_ctx.get("hp_drop_rate_ema", 0.0)) >= 0.25 and hp <= 0.72:
                anchor_r -= 24.0
            elif float(coord_ctx.get("pocket_dwell_pressure", 0.0)) >= 0.38 and n_close_7m == 0:
                anchor_r -= 20.0
            if float(coord_ctx.get("forward_sync_window", 0.0)) >= 0.35 and n_close_7m == 0 and not enemy_ctrl:
                anchor_r -= 22.0
        else:
            if float(coord_ctx.get("pocket_dwell_pressure", 0.0)) >= 0.18:
                anchor_r -= 26.0
            elif bool(coord_ctx.get("in_lower_right_pocket")) and float(coord_ctx.get("hp_drop_rate_ema", 0.0)) >= 0.14:
                anchor_r -= 22.0
            if float(coord_ctx.get("forward_sync_window", 0.0)) >= 0.40 and n_close_7m == 0 and not enemy_ctrl:
                anchor_r -= 20.0
    cand_anchor = Candidate(
        kind="hold_anchor_8192",
        executor_id="baseline_8192",
        target_zone="lower_right",
        route_bucket="anchor_corridor",
        eta_s=min(eta_anchor, 8.0),
        valid=True,
        p_succ=0.90,
        r_succ=max(20.0, anchor_r),
        time_cost=0.5 * min(eta_anchor, 6.0),
        extra_loss=10.0 if (close_pack and hp < 0.55) else 2.0,
        meta={"required_hold_s": float("inf"), "no_progress_s": 18.0},
    )

    candidates = [cand_anchor]
    if include_legacy_mdn:
        # 2. Sim2Real & Mid-Game Pressure Specialist: sim2real_mdn_v4 (`mdn_v4_final`, 485 DPM, Suite C 50%)
        # Causal Law 2 & 4: Massive +Δ (+162.6) in early/mid Sim2Real adversity & +9.0 in mid-game opus_guard!
        sim2real_active = (link_degraded_ema >= 0.28 and (enemy_ctrl or close_pack or tctx["trailing"]))
        midgame_guard_break = (now >= 75.0 and idle_no_enemy_s >= 8.0 and deep_turtle and opp_sum["corridor_feed_rate"] < 0.18)
        mdn_final_r = 56.0
        if sim2real_active and now <= 135.0:
            mdn_final_r = 108.0 * weights.w_outpost
        elif sim2real_active:
            mdn_final_r = 88.0 * weights.w_outpost
        elif midgame_guard_break:
            mdn_final_r = 92.0 * weights.w_break_stalemate
        elif close_pack and enemy_ctrl and not ally_cov and (not unified_guard or (n_close_7m == 0 and opp_sum["corridor_feed_rate"] < 0.15)):
            mdn_final_r = 84.0 * weights.w_survival
        cand_sim2real = Candidate(
            kind="sim2real_mdn_v4",
            executor_id="mdn_v4_final",
            target_zone="mid_corridor",
            route_bucket="mdn_v4_final",
            eta_s=3.5,
            valid=True,
            p_succ=0.84 if (sim2real_active or midgame_guard_break) else 0.72,
            r_succ=mdn_final_r,
            time_cost=2.0,
            extra_loss=4.0 if hp >= 0.50 else 10.0,
            abs_deadline_s=(now + 28.0) if (sim2real_active or midgame_guard_break) else None,
            fallback_kind="hold_anchor_8192",
            meta={"required_hold_s": 22.0, "no_progress_s": 14.0},
        )

        # 3. Anti-Turtle Specialist: break_turtle_v4 (`mdn_v4_best`, 2/4 vs opus_guard, 8.4s low stuck)
        turtle_break = (
            idle_no_enemy_s >= 10.0
            and deep_turtle
            and opp_sum["deep_turtle_rate"] >= 0.45
            and opp_sum["corridor_feed_rate"] < 0.12
            and hp >= 0.62
            and link_degraded_ema < 0.30
        )
        mdn_best_r = (98.0 * weights.w_break_stalemate) if turtle_break else 54.0
        cand_turtle = Candidate(
            kind="break_turtle_v4",
            executor_id="mdn_v4_best",
            target_zone="flank_mid",
            route_bucket="mdn_v4_best",
            eta_s=4.0,
            valid=True,
            p_succ=0.85 if turtle_break else 0.70,
            r_succ=mdn_best_r,
            time_cost=2.5,
            extra_loss=3.0 if hp >= 0.62 else 12.0,
            abs_deadline_s=(now + 30.0) if turtle_break else None,
            fallback_kind="hold_anchor_8192",
            meta={"required_hold_s": 24.0, "no_progress_s": 14.0},
        )
        candidates.extend((cand_sim2real, cand_turtle))

    if include_central_lock:
        # 4. Bounded Early Outpost Defense: defend_central_lock
        # Causal Law 3: Strong +Δ (+19.5 / +64.1) early under Sim2Real wolfpack/shadow,
        # strictly NEGATIVE (-151.9) late-game (>105s) or on clean-link hunter -> hard Action Mask!
        central_valid = bool(
            central_route_ok
            and enemy_ctrl
            and not ally_cov
            and link_degraded_ema >= 0.28
            and now <= 105.0
            and hp >= 0.55
        )
        cand_central = Candidate(
            kind="defend_central_lock",
            executor_id="central_lock",
            target_zone="own_central",
            route_bucket="central_direct",
            eta_s=eta_central,
            valid=central_valid,
            p_succ=0.82,
            r_succ=96.0 * weights.w_outpost if central_valid else 40.0,
            time_cost=1.2 * eta_central,
            extra_loss=14.0 if close_pack else 4.0,
            abs_deadline_s=min(now + 26.0, 112.0) if central_valid else None,
            fallback_kind="hold_anchor_8192",
            meta={"required_hold_s": 10.0, "no_progress_s": 10.0},
        )
        candidates.append(cand_central)

    # 5 & 6 (v2 Ally-Coord Extension): Coordinated Forward Press + Anti-Pocket Reposition
    if coord_ctx is not None:
        sync_win = float(coord_ctx.get("forward_sync_window", 0.0))
        peer_alive = float(coord_ctx.get("peer_alive_frac", 0.0))
        force_bal = float(coord_ctx.get("local_force_balance", 0.0))
        hp_drop_ema = float(coord_ctx.get("hp_drop_rate_ema", 0.0))
        pocket_press = float(coord_ctx.get("pocket_dwell_pressure", 0.0))
        in_pocket = bool(coord_ctx.get("in_lower_right_pocket", False))

        # 5. Coordinated Forward Press (`ally_v2_s25k` / `ally_v3_press` / `forward_core_v1`)
        # Action Mask: NEVER push 1v4 into rushers or when own outpost is lost!
        if forward_core_mode:
            press_valid = bool(
                hp >= 0.45
                and not close_pack
                and not enemy_ctrl
                and force_bal >= -0.35
            )
            press_trigger = bool(
                press_valid
                and (
                    sync_win >= 0.12
                    or float(coord_ctx.get("peer_front_x", 0.0)) >= 9.5
                    or idle_no_enemy_s >= 2.5
                    or n_close_7m == 0
                )
            )
            if highland_evade_mode == "ambush_only":
                # 2773 Tunnel-Clean mode: NEVER abort full-HP lower-tunnel entry via legacy 2772 pocket dwell.
                pocket_danger = bool(
                    n_close_7m == 0
                    and not close_pack
                    and (
                        (hp_drop_ema >= 0.22 and hp <= 0.75)
                        or (now >= 40.0 and idle_no_enemy_s >= 10.0 and deep_turtle)
                    )
                )
                if pocket_danger:
                    press_trigger = False
            else:
                pocket_danger = (
                    (in_pocket and hp_drop_ema >= 0.20 and hp <= 0.78)
                    or (in_pocket and float(coord_ctx.get("local_dwell_s", 0.0)) >= 6.0 and n_close_7m == 0)
                )
                if highland_evade_mode == "ambush":
                    ambush_trigger = bool(
                        n_close_7m == 0
                        and not close_pack
                        and (
                            (hp_drop_ema >= 0.20 and hp <= 0.80)
                            or float(coord_ctx.get("local_dwell_s", 0.0)) >= 5.0
                            or (idle_no_enemy_s >= 7.0 and deep_turtle)
                        )
                    )
                    if ambush_trigger:
                        pocket_danger = True
                        press_trigger = False
                elif highland_evade_mode:
                    pocket_danger = bool(
                        pocket_danger
                        or (enemy_ctrl and hp >= 0.48 and not close_pack and n_close_7m == 0)
                        or (hp_drop_ema >= 0.22 and hp <= 0.78 and n_close_7m == 0)
                    )
            evade_valid = bool(hp >= 0.35 and not close_pack)
        elif strict_rusher_guard:
            press_valid = bool(
                n_close_7m == 0
                and peer_alive >= 0.60
                and hp >= 0.55
                and not close_pack
                and not enemy_ctrl
                and opp_sum["corridor_feed_rate"] < 0.22
                and force_bal >= -0.15
            )
            press_trigger = (sync_win >= 0.30 and n_close_7m == 0) or (deep_turtle and idle_no_enemy_s >= 5.0 and peer_alive >= 0.60)
            pocket_danger = (
                (in_pocket and hp_drop_ema >= 0.25 and hp <= 0.72)
                or (pocket_press >= 0.38 and n_close_7m == 0 and hp <= 0.75)
            )
            evade_valid = bool(hp >= 0.35 and (n_close_7m == 0 or hp <= 0.65) and opp_sum["corridor_feed_rate"] < 0.28)
        else:
            press_valid = bool(
                peer_alive >= 0.60
                and hp >= 0.52
                and not close_pack
                and not enemy_ctrl
                and opp_sum["corridor_feed_rate"] < 0.30
                and force_bal >= -0.25
            )
            press_trigger = (sync_win >= 0.35 and n_close_7m == 0) or (deep_turtle and idle_no_enemy_s >= 6.0 and peer_alive >= 0.60)
            pocket_danger = (pocket_press >= 0.18) or (in_pocket and hp_drop_ema >= 0.14) or (in_pocket and force_bal < -0.20)
            evade_valid = bool(hp >= 0.35)

        cand_press = Candidate(
            kind="coordinated_forward_press",
            executor_id="ally_press",
            target_zone="enemy_flank",
            route_bucket="ally_forward",
            eta_s=4.5,
            valid=press_valid,
            p_succ=0.86 if press_trigger else 0.68,
            r_succ=(108.0 * weights.w_break_stalemate) if press_trigger else 52.0,
            time_cost=2.0,
            extra_loss=3.0 if hp >= 0.65 else 10.0,
            abs_deadline_s=(now + 26.0) if press_trigger else None,
            fallback_kind="hold_anchor_8192",
            meta={"required_hold_s": 22.0, "no_progress_s": 16.0},
        )

        # 6. Anti-Pocket Reposition (`ally_v2_final` / `ally_v3_evade`)
        cand_evade = Candidate(
            kind="anti_pocket_reposition",
            executor_id="ally_evade",
            target_zone="mid_flank",
            route_bucket="ally_reposition",
            eta_s=3.5,
            valid=evade_valid,
            p_succ=0.85 if pocket_danger else 0.70,
            r_succ=(106.0 * weights.w_survival) if pocket_danger else 54.0,
            time_cost=1.8,
            extra_loss=3.0,
            abs_deadline_s=(now + 20.0) if pocket_danger else None,
            fallback_kind="hold_anchor_8192",
            meta={"required_hold_s": 16.0, "no_progress_s": 14.0},
        )
        candidates.extend([cand_press, cand_evade])

    events: list[PreemptEvent] = []

    # 5. Urgent Preemption Event: Emergency Supply Recovery (preempt_only)
    if demand_active:
        supply_cand = Candidate(
            kind="emergency_supply",
            executor_id="recovery_supervisor",
            target_zone="own_supply",
            route_bucket="supply_route",
            eta_s=6.0,
            valid=True,
            p_succ=0.95,
            r_succ=140.0,
            time_cost=0.0,
            extra_loss=0.0,
            meta={"preempt_only": True, "required_hold_s": float("inf"), "no_progress_s": 30.0},
        )
        events.append(
            PreemptEvent(
                kind="resource_critical",
                severity=10.0,
                issued_at=math.floor(now),
                expires_at=now + 45.0,
                payload={"candidate": supply_cand},
            )
        )

    return weights, candidates, events
