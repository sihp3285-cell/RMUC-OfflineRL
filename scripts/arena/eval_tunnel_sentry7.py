"""Paired Evaluation Suite inside Isolated `2773 S27-T` Folding Omni Sentry + Asymmetric Range (7m/10m/14m) Arena.

Supports side-by-side paired comparison of:
  - `baseline_8192_stable` (frozen 2772 reference baseline running on 2773)
  - `tunnel_forward_v1` (standalone v1 checkpoint with wing-only `project_tunnel_safe_goal`)
  - `tunnel_forward_v2` (standalone v2 checkpoint with E3 `project_multi_route_goal(..., keep_central_deck=True)`)
  - `D_tunnel_v2_7p` (E2 `DecisionArchController` with native 2773 `incumbent_ctrl`, `deep_hp_enter=0.50`, & E3 `goal_projector`)
  - `D_tunnel_forward_7p` (legacy v1 architecture wrapper)
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from rm_rl.ally_coord7.controller import AllyCoordMDNController
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.decision_arch7.controller import DecisionArchController
from rm_rl.league_v2.pool import load_pool_v2, register_pool_v2_in_config
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.radar_stability.policy import StableController
from rm_rl.realism_eval7.diagnostics import analyze_match_trace
from rm_rl.recovery_supervisor7 import run as native
from rm_rl.tunnel_sentry7.corridor import project_multi_route_goal
from rm_rl.tunnel_sentry7.env import TunnelAsymmetricArena, make_tunnel_config, project_tunnel_safe_goal
from rm_rl.tunnel_sentry7.tunnel_planner import TunnelPlanner
from scripts.arena.eval_full_pool24 import build_full_pool24_specs
from scripts.arena.eval_league_v2_matrix import analyze_forward_spatial_trace, render_report
from scripts.arena.validate_radar_resilience import trace_path


DEFAULT_POOL_2773 = ROOT / "configs/league/pool_2773_v2.json"


def _unstick_valid_2773(cand: np.ndarray) -> bool:
    """Allow 2773 unstick escapes across tunnels & Central Highland Deck; exclude only center pedestal."""
    cx, cy = float(cand[0]), float(cand[1])
    return not (13.0 <= cx <= 15.0 and 6.5 <= cy <= 8.5)


def _project_deck_open(origin, goal, planner):
    goal = project_multi_route_goal(origin, goal, planner, keep_central_deck=True)
    if (
        origin is not None
        and planner is not None
        and math.dist(origin, goal) > 2.2
        and not planner.segment(origin, goal)
    ):
        wp = planner.waypoint(origin, goal, lookahead=3.6)
        if wp is not None:
            goal = np.asarray(wp, dtype=np.float32)
    return goal


class TunnelForwardController(AllyCoordMDNController):
    """Standalone `2773 S27-T` controller supporting either legacy wing-only or E3 multi-route deck projection."""

    def __init__(self, *args, keep_central_deck: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_central_deck = bool(keep_central_deck)

    def _base_predict(self, env, row, defense_goal=None):
        goal = super()._base_predict(env, row, defense_goal)
        if self.action_source == "chase_network" and goal is not None:
            origin = localization(row["obs"][:334])
            if self.keep_central_deck:
                goal = _project_deck_open(origin, goal, getattr(env, "planner", None))
            else:
                goal = project_tunnel_safe_goal(origin, goal, getattr(env, "planner", None))
        return goal


def _run_tunnel_game(args: tuple) -> dict:
    base_cfg, sys_name, spec, ally_path, out_root, sig, ckpt_path, ckpt_v1_path = args
    torch.set_num_threads(1)
    local_out = out_root / sys_name / spec["suite"] / f"{spec['opponent']}__with__{spec['teammate']}"
    local_cfg = make_tunnel_config(dict(base_cfg, output=str(local_out)))
    job = {"opponent": spec["opponent"], "seed": spec["seed"], "side": spec["side"]}

    def make_adapter(sensor_cfg, side, seed):
        return LinkAdapter(sensor_cfg, side, seed, links=scenario(spec["link"]))

    def make_controller(cfg, return_enabled, route_enabled):
        if sys_name == "baseline_8192_stable":
            return StableController(cfg, return_enabled=return_enabled, route_enabled=route_enabled)
        if sys_name == "tunnel_forward_v1":
            p = ckpt_v1_path or ckpt_path
            return TunnelForwardController(
                cfg, p, return_enabled=return_enabled, route_enabled=route_enabled, corridor_guard=False, keep_central_deck=False
            )
        if sys_name in ("tunnel_forward_v2", "tunnel_forward_v3"):
            return TunnelForwardController(
                cfg, ckpt_path, return_enabled=return_enabled, route_enabled=route_enabled, corridor_guard=False, keep_central_deck=True
            )
        if sys_name in ("D_tunnel_v2_7p", "D_tunnel_v3_7p"):
            # Full Task E2 + E3 integration:
            # - Native 2773 multi-route incumbent_ctrl (zero old 2772 baseline_8192 drag!)
            # - Deep-zone recovery preemption deep_hp_enter=0.50 (x>=16m & HP<50% -> clean retreat!)
            # - Outer goal_projector keeping Central Highland Deck + both 250mm tunnels open!
            native_incumbent = AllyCoordMDNController(
                cfg, ckpt_path, return_enabled=return_enabled, route_enabled=route_enabled, corridor_guard=False
            )
            ctrl = DecisionArchController(
                cfg,
                group="D_forward_core_7p",
                ally_press_ckpt=ckpt_path,
                ally_evade_ckpt=ckpt_path,
                incumbent_ctrl=native_incumbent,
                goal_projector=_project_deck_open,
                deep_hp_enter=0.50,
            )
            if ctrl.ally_press is not None:
                ctrl.ally_press.corridor_guard = False
            if ctrl.ally_evade is not None:
                ctrl.ally_evade.corridor_guard = False
            return ctrl
        if sys_name in ("D_dual_native_2773", "D_dual_native_2773_pure"):
            # Pure Dual-Expert Native 2773 (Task E2 + E3 + F2/F3 + G1-G3: ZERO 8192, ZERO legacy 2772 mdn_v4!):
            # - incumbent_ctrl & ally_evade_ctrl: v3 (Central Highland Deck + Midfield Control + 0.7% pocket + survival)
            # - ally_press_ctrl: v1 (Fast Dual-Tunnel Blitz, 52% EH, 55% FoeCtrl, 481 DPM)
            # - disable_legacy_mdn=True (0% legacy 2772 leakage), explicit GRU reset on handoff,
            #   2773 unstick_valid_fn + unstick_in_recovery=True (6s), deep_hp_enter=0.50!
            p_v1 = ckpt_v1_path or ckpt_path
            native_incumbent = TunnelForwardController(
                cfg, ckpt_path, return_enabled=return_enabled, route_enabled=route_enabled, corridor_guard=False, keep_central_deck=True
            )
            press_ctrl = TunnelForwardController(
                cfg, p_v1, return_enabled=False, route_enabled=False, corridor_guard=False, keep_central_deck=False
            )
            evade_ctrl = TunnelForwardController(
                cfg, ckpt_path, return_enabled=False, route_enabled=False, corridor_guard=False, keep_central_deck=True
            )
            return DecisionArchController(
                cfg,
                group="D_forward_core_7p",
                incumbent_ctrl=native_incumbent,
                ally_press_ctrl=press_ctrl,
                ally_evade_ctrl=evade_ctrl,
                disable_legacy_mdn=True,
                goal_projector=None,
                deep_hp_enter=0.50,
                unstick_valid_fn=_unstick_valid_2773,
                unstick_in_recovery=True,
                recovery_stall_s=6.0,
            )
        if sys_name == "D_dual_v1_primary_2773":
            # Forward-Primary Pure Native 2773 (ZERO 8192, ZERO legacy 2772 mdn_v4!):
            # - incumbent_ctrl & ally_press_ctrl: v1 (Dual-Tunnel Outpost Disruptor — never locked out by enemy_ctrl!)
            # - ally_evade_ctrl: v3 (Central Highland Deck + Midfield Control escape when pressured/camped!)
            # - deep_hp_enter=0.50 preempts deep enemy-half dives before death; Task G GRU reset & recovery unstick!
            p_v1 = ckpt_v1_path or ckpt_path
            native_incumbent = TunnelForwardController(
                cfg, p_v1, return_enabled=return_enabled, route_enabled=route_enabled, corridor_guard=False, keep_central_deck=False
            )
            evade_ctrl = TunnelForwardController(
                cfg, ckpt_path, return_enabled=False, route_enabled=False, corridor_guard=False, keep_central_deck=True
            )
            return DecisionArchController(
                cfg,
                group="D_forward_core_7p",
                incumbent_ctrl=native_incumbent,
                ally_press_ctrl=native_incumbent,  # Share v1 instance so baseline<->press keeps GRU continuity!
                ally_evade_ctrl=evade_ctrl,
                disable_legacy_mdn=True,
                goal_projector=None,
                deep_hp_enter=0.50,
                unstick_valid_fn=_unstick_valid_2773,
                unstick_in_recovery=True,
                recovery_stall_s=6.0,
            )
        if sys_name == "D_tunnel_forward_7p":
            p = ckpt_v1_path or ckpt_path
            ctrl = DecisionArchController(cfg, group="D_forward_core_7p", ally_press_ckpt=p, ally_evade_ckpt=p)
            if ctrl.ally_press is not None:
                ctrl.ally_press.corridor_guard = False
            if ctrl.ally_evade is not None:
                ctrl.ally_evade.corridor_guard = False
            return ctrl
        return DecisionArchController(cfg, group=sys_name)

    def make_env(cfg):
        return TunnelAsymmetricArena(cfg, chassis_perturb=bool(spec.get("chassis_perturb", False)), ally_path=ally_path, asymmetric_range=True)

    def attach(env, cfg):
        env.planner = TunnelPlanner(env.guard, env.side, body=2773)
        env.execution_counts = Counter()

    job_sig = hashlib.sha256(
        json.dumps({"sig": sig, "sys": sys_name, "spec": spec, "model": 2773}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    with patch.object(arena_env, "ProtocolAdapter", make_adapter), \
         patch.object(native, "attach", attach), \
         patch.object(native, "Env", make_env), \
         patch.object(native, "Controller", make_controller):
        result = native.one(local_cfg, job, "resources_return", job_sig)

    t_path = trace_path(local_out, job)
    assert result["is_complete_game"] and result["metrics"]["finished"]
    assert digest(t_path) == result["trace_sha256"]
    diag = analyze_match_trace(t_path, side=spec["side"], metrics=result["metrics"])
    spatial = analyze_forward_spatial_trace(t_path)
    return {
        "system": sys_name,
        "benchmark": "tunnel_2773_asym",
        "suite": spec["suite"],
        "opponent": spec["opponent"],
        "teammate": spec["teammate"],
        "link": spec["link"],
        "seed": spec["seed"],
        "side": spec["side"],
        "trace_path": str(t_path),
        "trace_sha256": result["trace_sha256"],
        "wall_s": round(float(result["wall_s"]), 2),
        "metrics": result["metrics"],
        "diagnostics": diag,
        "spatial": spatial,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True, help="Primary trained 2773 checkpoint (v2).")
    parser.add_argument("--ckpt-v1", type=Path, default=None, help="Optional v1 checkpoint for side-by-side comparison.")
    parser.add_argument("--pool", type=Path, default=None, help="Defaults to pool_2773_v2.json if present.")
    parser.add_argument(
        "--systems",
        nargs="+",
        default=["D_full_7p_v4", "tunnel_forward_v2", "D_tunnel_v2_7p"],
    )
    parser.add_argument("--mode", choices=("quick12", "quick16", "full52"), default="quick16")
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    base_cfg_raw = json.loads((ROOT / "configs/radar/adaptive_cross7_engineering_fresh_v1.json").read_text(encoding="utf-8"))
    if args.pool is not None:
        pool = json.loads(args.pool.resolve().read_text(encoding="utf-8"))
    elif DEFAULT_POOL_2773.exists():
        pool = json.loads(DEFAULT_POOL_2773.read_text(encoding="utf-8"))
    else:
        pool = load_pool_v2()
    base_cfg, _, ally_paths = register_pool_v2_in_config(base_cfg_raw, pool)

    if args.mode == "full52":
        specs = build_full_pool24_specs(pool, seed_base=26171000, diverse_allies=True)
    else:
        probe_opps = [
            ("base_strong", "gemini38_2027_hunter", "strategy3_baseline"),
            ("base_strong", "opus_guard", "aggressive_wingman_ally"),
            ("base_strong", "opus_assault", "gemini38_2027_blitz"),
            ("expanded_builtin", "gpt61_2027_control", "strategy3_baseline"),
            ("expanded_builtin", "gpt61_2027_pressure", "deepseek_flash_2027_anchor"),
            ("historical_exploiter", "wolfpack_anti_sentry", "gemini38_2027_blitz"),
        ]
        if args.mode == "quick16":
            probe_opps.extend([
                ("anti_tunnel_exploiter", "tunnel_camper_ambush", "aggressive_wingman_ally"),
                ("anti_tunnel_exploiter", "tunnel_split_blocker", "gemini38_2027_blitz"),
            ])
        specs = []
        for i, (tier, opp, ally) in enumerate(probe_opps):
            for j, side in enumerate(("red", "blue")):
                specs.append(
                    {
                        "suite": f"t2773_{tier}",
                        "opponent": opp,
                        "teammate": ally,
                        "link": "reference",
                        "chassis_perturb": False,
                        "seed": 26171000 + i * 100 + j,
                        "side": side,
                    }
                )
    write(out_root / "specs.json", specs)

    ckpt_resolved = str(args.ckpt.resolve())
    ckpt_v1_resolved = str(args.ckpt_v1.resolve()) if args.ckpt_v1 is not None else None
    code_paths = [Path(__file__).resolve(), args.ckpt.resolve()]
    if args.ckpt_v1 is not None:
        code_paths.append(args.ckpt_v1.resolve())
    hashes = {str(p): digest(p) for p in code_paths}
    sig = hashlib.sha256(json.dumps({"hashes": hashes, "systems": args.systems, "model": 2773}, sort_keys=True).encode("utf-8")).hexdigest()
    write(out_root / "manifest.json", {"signature": sig, "hashes": hashes, "systems": args.systems, "sentry_model": 2773})

    tasks = []
    for sys_name in args.systems:
        for spec in specs:
            local_out = out_root / sys_name / spec["suite"] / f"{spec['opponent']}__with__{spec['teammate']}"
            local_out.mkdir(parents=True, exist_ok=True)
            write(local_out / "manifest.json", {"signature": sig, "hashes": hashes, "systems": args.systems})
            tasks.append((base_cfg, sys_name, spec, ally_paths[spec["teammate"]], out_root, sig, ckpt_resolved, ckpt_v1_resolved))

    print(f"[EVAL-2773] Launching {len(tasks)} matches ({len(specs)}/sys, 2773 Folding Omni + Asym 7/10/14m) on {args.workers} workers...", flush=True)
    results = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_run_tunnel_game, t) for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            m, sp = rec["metrics"], rec["spatial"]
            print(
                f"[{len(results):02d}/{len(tasks)}] {rec['system']:20s} {rec['opponent']:23s} ({rec['side']:4s}): "
                f"win={int(m['win'])} dmg={m['damage_dealt']:5.0f} d={m['deaths']} "
                f"eh={sp['enemy_half_pct']:4.1f}% mid={sp['lane_mid_pct']:4.1f}% maxX={rec['diagnostics']['pos_x_max']:5.2f}m pk={sp['pocket_pct']:4.1f}%",
                flush=True,
            )

    results.sort(key=lambda r: (args.systems.index(r["system"]), r["opponent"], r["side"]))
    write(out_root / "episodes.json", results)
    wall = time.monotonic() - t0
    report_md = render_report(results, args.systems, wall)
    (out_root / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"\n[EVAL-2773] Complete in {wall:.1f}s -> {out_root / 'REPORT.md'}\n", flush=True)
    print(report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
