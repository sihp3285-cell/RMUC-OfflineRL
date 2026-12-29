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
import gzip
import re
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
from rm_rl.league_v2.pool import DEFAULT_POOL_V2_PATH, register_pool_v2_in_config
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.radar_stability.policy import StableController
from rm_rl.realism_eval7.diagnostics import analyze_match_trace
from rm_rl.recovery_supervisor7 import run as native
from rm_rl.tunnel_sentry7.corridor import project_deck_goal, project_multi_route_goal
from rm_rl.tunnel_sentry7.env import TunnelAsymmetricArena, make_tunnel_config, project_tunnel_safe_goal
from rm_rl.tunnel_sentry7.native_router import NativeDualRouter
from rm_rl.tunnel_sentry7.paired_audit import (
    audit_paired_flips,
    make_paired_threshold_specs,
    render_paired_audit_markdown,
)
from rm_rl.tunnel_sentry7.tunnel_planner import TunnelPlanner
from scripts.arena.eval_full_pool24 import build_full_pool24_specs
from scripts.arena.eval_league_v2_matrix import analyze_forward_spatial_trace, render_report
from scripts.arena.validate_radar_resilience import trace_path


DEFAULT_POOL_2773 = ROOT / "configs/league/pool_2773_v2.json"
DEFAULT_SEED_BASE = 26171000
DUAL_V1_PRIMARY_HP_ENTER = {
    "D_dual_v1_primary_2773": 0.50,
    "D_dual_v1_primary_2773_hp40": 0.40,
}
DUAL_V1_PRIMARY_OVERRIDES = {
    "D_dual_v1_primary_2773": {},
    "D_dual_v1_primary_2773_hp40": {"deep_hp_enter": 0.40},
    "D_dual_v1_primary_2773_p85": {
        "stall_radius_m": 0.85,
        "unstick_escape_m": 1.60,
        "unstick_hold_s": 4.0,
    },
    "D_dual_v1_primary_2773_p85_nocl": {
        "stall_radius_m": 0.85,
        "unstick_escape_m": 1.60,
        "unstick_hold_s": 4.0,
        "disable_central_lock": True,
    },
    "D_dual_v1_primary_2773_p85_v3ctrl": {
        "stall_radius_m": 0.85,
        "unstick_escape_m": 1.60,
        "unstick_hold_s": 4.0,
        "disable_central_lock": True,
        "highland_evade_mode": True,
    },
    "D_dual_v1_primary_2773_p85_v3ambush": {
        "stall_radius_m": 0.85,
        "unstick_escape_m": 1.60,
        "unstick_hold_s": 4.0,
        "disable_central_lock": True,
        "highland_evade_mode": "ambush",
    },
    "D_dual_v1_primary_2773_clean50": {
        "stall_radius_m": 0.85,
        "stall_delay_s": 6.0,
        "unstick_escape_m": 1.60,
        "unstick_hold_s": 4.0,
        "disable_central_lock": True,
        "highland_evade_mode": "ambush_only",
    },
    "D_dual_v1_primary_2773_clean40": {
        "deep_hp_enter": 0.40,
        "stall_radius_m": 0.85,
        "stall_delay_s": 6.0,
        "unstick_escape_m": 1.60,
        "unstick_hold_s": 4.0,
        "disable_central_lock": True,
        "highland_evade_mode": "ambush_only",
    },
}


def _unstick_valid_2773(cand: np.ndarray) -> bool:
    """Allow 2773 unstick escapes across tunnels & Central Highland Deck; exclude only center pedestal."""
    cx, cy = float(cand[0]), float(cand[1])
    return not (13.0 <= cx <= 15.0 and 6.5 <= cy <= 8.5)


def build_dual_v1_primary_kwargs(deep_hp_enter: float) -> dict:
    """Return invariant DecisionArchController kwargs for 0.50/0.40 paired threshold sweeps."""
    if not (0.0 < float(deep_hp_enter) <= 1.0):
        raise ValueError("deep_hp_enter must be in (0, 1]")
    return {
        "group": "D_forward_core_7p",
        "disable_legacy_mdn": True,
        "goal_projector": None,
        "deep_hp_enter": float(deep_hp_enter),
        "unstick_valid_fn": _unstick_valid_2773,
        "unstick_in_recovery": True,
        "recovery_stall_s": 6.0,
    }


def build_eval_specs(pool: dict, mode: str, seed_base: int = DEFAULT_SEED_BASE) -> list[dict]:
    """Build deterministic evaluation specs; non-default `seed_base` generates fresh non-overlapping paired seeds."""
    if mode not in ("quick12", "quick16", "full52", "full"):
        raise ValueError(f"unsupported mode: {mode}")
    if type(seed_base) is not int or seed_base < 0:
        raise ValueError("seed_base must be a nonnegative integer")
    if mode in ("full52", "full"):
        allies = [entry["id"] for entry in pool["teammates"]]
        if not allies or len(set(allies)) != len(allies):
            raise ValueError("full schedule requires distinct teammate IDs")
        base_specs = build_full_pool24_specs(pool, seed_base=DEFAULT_SEED_BASE, diverse_allies=True)
        # Keep the historical builder untouched. Alternate first side within
        # each rotation and reverse on the next lap for even-sized rosters.
        for i in range(len(pool["opponents"])):
            lap, slot = divmod(i, len(allies))
            first = (slot + lap) % 2
            for j, spec in enumerate(base_specs[2*i:2*i+2]):
                spec["teammate"] = allies[slot]
                spec["side"] = ("red", "blue")[first ^ j]
    else:
        probe_opps = [
            ("base_strong", "gemini38_2027_hunter", "strategy3_baseline"),
            ("base_strong", "opus_guard", "aggressive_wingman_ally"),
            ("base_strong", "opus_assault", "gemini38_2027_blitz"),
            ("expanded_builtin", "gpt61_2027_control", "strategy3_baseline"),
            ("expanded_builtin", "gpt61_2027_pressure", "deepseek_flash_2027_anchor"),
            ("historical_exploiter", "wolfpack_anti_sentry", "gemini38_2027_blitz"),
        ]
        if mode == "quick16":
            probe_opps.extend([
                ("anti_tunnel_exploiter", "tunnel_camper_ambush", "aggressive_wingman_ally"),
                ("anti_tunnel_exploiter", "tunnel_split_blocker", "gemini38_2027_blitz"),
            ])
        base_specs = []
        for i, (tier, opp, ally) in enumerate(probe_opps):
            for j, side in enumerate(("red", "blue")):
                base_specs.append(
                    {
                        "suite": f"t2773_{tier}",
                        "opponent": opp,
                        "teammate": ally,
                        "link": "reference",
                        "chassis_perturb": False,
                        "seed": DEFAULT_SEED_BASE + i * 100 + j,
                        "side": side,
                    }
                )
    if seed_base == DEFAULT_SEED_BASE:
        return base_specs
    if mode in ("full", "full52"):
        # Skipping a single occupied seed would flip every subsequent parity.
        # Advance the complete block past any overlap with the legacy schedule.
        for occupied in sorted(s["seed"] for s in base_specs):
            if seed_base <= occupied < seed_base + len(base_specs):
                seed_base = occupied + 1
    return make_paired_threshold_specs(base_specs, seed_base)


def write_paired_audit(out_root: Path, records: list[dict], sys_a: str, sys_b: str) -> dict:
    """Compute paired flip audit and persist `paired_audit.json` & `paired_audit.md`."""
    audit = audit_paired_flips(records, sys_a, sys_b, match_seed=True)
    write(out_root / "paired_audit.json", audit)
    (out_root / "paired_audit.md").write_text(render_paired_audit_markdown(audit), encoding="utf-8")
    return audit


def _project_deck_open(origin, goal, planner):
    return project_deck_goal(origin, goal, planner)


class _TraceHeightArena(TunnelAsymmetricArena):
    """Record post-step height only in projection comparisons, never in observations."""
    def step(self, goal, trace=False):
        row = super().step(goal, trace=trace)
        if trace:
            from rm_rl.continuous.env import sentry
            row["trace"]["sentry_z_m"] = sentry(self.frame, self.side).get("z")
        return row


class TunnelForwardController(AllyCoordMDNController):
    """Standalone `2773 S27-T` controller supporting either legacy wing-only or E3 multi-route deck projection."""

    def __init__(self, *args, keep_central_deck: bool = False, use_waypoint: bool = True, scoped=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.keep_central_deck = bool(keep_central_deck)
        self.use_waypoint = use_waypoint
        self.scoped = scoped

    def _base_predict(self, env, row, defense_goal=None):
        goal = super()._base_predict(env, row, defense_goal)
        if self.action_source == "chase_network" and goal is not None:
            origin = localization(row["obs"][:334])
            if self.keep_central_deck:
                planner = getattr(env, "planner", None)
                if self.scoped:
                    goal = project_deck_goal(origin, goal, planner, scoped=True)
                elif self.use_waypoint:
                    goal = _project_deck_open(origin, goal, planner)
                else:
                    goal = project_multi_route_goal(origin, goal, planner, keep_central_deck=True)
            else:
                goal = project_tunnel_safe_goal(origin, goal, getattr(env, "planner", None))
        return goal


def candidate_paths(items, systems):
    paths = {}
    for item in items:
        label, sep, path = item.partition("=")
        if not sep or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", label):
            raise ValueError("expected --candidate label=path")
        if label in paths or label in systems or label.startswith(("D_", "N_", "tunnel_forward_", "baseline_")):
            raise ValueError(f"duplicate or reserved candidate: {label}")
        file = Path(path).resolve()
        if not file.is_file():
            raise ValueError(f"missing candidate: {file}")
        paths[label] = str(file)
    return paths


def trace_modes(path):
    # Each snapshot contains cumulative counts, including held ticks.
    last = None
    with gzip.open(path, "rb") as stream:
        for line in stream:
            if line.strip():
                last = line
    if last is None:
        raise ValueError(f"empty trace: {path}")
    return json.loads(last)["decision"]["supervision"].get("comp_tick_counts")


def development_report(rows, candidates, train_ids):
    base = "tunnel_forward_v1"
    report = {}
    lines = ["## 候选模型配对", "模式统计按网络输出步累计，含保持步。基线使用历史投影，候选使用中央通道投影。",
             "", "|分组|系统|胜场/局数|相对基线净胜|精确 p|模式 0/1/2/3 步数|",
             "|---|---|---|---|---|---|"]
    for name, seen in (("all", None), ("train_pool", True), ("dev", False)):
        subset = [r for r in rows if seen is None or (r["opponent"] in train_ids) == seen]
        if not subset:
            continue
        report[name] = {}
        for label in [base, *candidates]:
            games = [r for r in subset if r["system"] == label]
            counts = Counter()
            for game in games:
                if game["comp_tick_counts"] is None:
                    raise ValueError(f"missing mode telemetry for {label}")
                counts.update(game["comp_tick_counts"])
            wins = sum(int(r["metrics"]["win"]) for r in games)
            entry = dict(wins=wins, games=len(games), comp_tick_counts=dict(counts))
            net = p = "—"
            if label != base:
                audit = audit_paired_flips(subset, base, label)
                if not audit["is_complete_paired"]:
                    raise ValueError(f"incomplete pairs: {name}/{label}")
                entry["paired"] = audit
                net, p = audit["net_win_diff"], audit["mcnemar_exact_p"]
            report[name][label] = entry
            ticks = "/".join(str(counts[f"mode_{i}"]) for i in range(4))
            lines.append(f"|{name}|{label}|{wins}/{len(games)}|{net}|{p}|{ticks}|")
    return report, "\n".join(lines)


def _run_tunnel_game(args: tuple) -> dict:
    base_cfg, sys_name, spec, ally_path, out_root, sig, ckpt_path, ckpt_v1_path, *extra = args
    candidate = extra[0] if extra else None
    projection = extra[1] if len(extra) > 1 else None
    if not ally_path:
        raise ValueError(f"Missing path for scheduled teammate {spec['teammate']}")
    ally_path = str(Path(ally_path).resolve(strict=True))
    ally_hash = digest(Path(ally_path))
    torch.set_num_threads(1)
    local_out = out_root / sys_name / spec["suite"] / f"{spec['opponent']}__with__{spec['teammate']}"
    local_cfg = make_tunnel_config(dict(base_cfg, output=str(local_out)))
    job = {"opponent": spec["opponent"], "seed": spec["seed"], "side": spec["side"]}

    def make_adapter(sensor_cfg, side, seed):
        return LinkAdapter(sensor_cfg, side, seed, links=scenario(spec["link"]))

    def make_controller(cfg, return_enabled, route_enabled):
        if candidate:
            return TunnelForwardController(cfg, candidate, return_enabled=return_enabled,
                                           route_enabled=route_enabled, corridor_guard=False,
                                           keep_central_deck=True, use_waypoint=projection != "direct",
                                           scoped=projection == "scoped")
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
        if sys_name in ("N_native_v1_v3_shadow", "N_native_v1_v3_router"):
            # Lightweight native 2773 dual-expert router (zero legacy 2772 DecisionArchController wrapper):
            # - Fresh primary (v1) and fallback (v3) instances per match;
            # - shadow=True never invokes v3 (action-equivalent to tunnel_forward_v1, telemetry only).
            p_v1 = ckpt_v1_path or ckpt_path
            primary_ctrl = TunnelForwardController(
                cfg, p_v1, return_enabled=return_enabled, route_enabled=route_enabled, corridor_guard=False, keep_central_deck=False
            )
            fallback_ctrl = TunnelForwardController(
                cfg, ckpt_path, return_enabled=False, route_enabled=False, corridor_guard=False, keep_central_deck=True
            )
            return NativeDualRouter(
                primary_ctrl,
                fallback_ctrl,
                shadow=(sys_name == "N_native_v1_v3_shadow"),
            )
        if sys_name in DUAL_V1_PRIMARY_OVERRIDES:
            # Forward-Primary Pure Native 2773 (ZERO 8192, ZERO legacy 2772 mdn_v4!):
            # - incumbent_ctrl & ally_press_ctrl: v1 (Dual-Tunnel Outpost Disruptor — never locked out by enemy_ctrl!)
            # - ally_evade_ctrl: v3 (Central Highland Deck + Midfield Control escape when pressured/camped!)
            # - Small-step variants differ ONLY by their explicit override dict in DUAL_V1_PRIMARY_OVERRIDES.
            p_v1 = ckpt_v1_path or ckpt_path
            native_incumbent = TunnelForwardController(
                cfg, p_v1, return_enabled=return_enabled, route_enabled=route_enabled, corridor_guard=False, keep_central_deck=False
            )
            evade_ctrl = TunnelForwardController(
                cfg, ckpt_path, return_enabled=False, route_enabled=False, corridor_guard=False, keep_central_deck=True
            )
            overrides = dict(DUAL_V1_PRIMARY_OVERRIDES[sys_name])
            hp_enter = overrides.pop("deep_hp_enter", 0.50)
            ctrl_kwargs = build_dual_v1_primary_kwargs(hp_enter)
            ctrl_kwargs.update(overrides)
            return DecisionArchController(
                cfg,
                incumbent_ctrl=native_incumbent,
                ally_press_ctrl=native_incumbent,  # Share v1 instance so baseline<->press keeps GRU continuity!
                ally_evade_ctrl=evade_ctrl,
                **ctrl_kwargs,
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
        cls = _TraceHeightArena if projection else TunnelAsymmetricArena
        return cls(cfg, chassis_perturb=bool(spec.get("chassis_perturb", False)), ally_path=ally_path, asymmetric_range=True)

    def attach(env, cfg):
        env.planner = TunnelPlanner(env.guard, env.side, body=2773)
        env.execution_counts = Counter()

    job_sig = hashlib.sha256(
        json.dumps({"sig": sig, "sys": sys_name, "spec": spec, "model": 2773, "ally_path": ally_path, "ally_hash": ally_hash}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    with patch.object(arena_env, "ProtocolAdapter", make_adapter), \
         patch.object(native, "attach", attach), \
         patch.object(native, "Env", make_env), \
         patch.object(native, "Controller", make_controller):
        result = native.one(local_cfg, job, "resources_return", job_sig)

    actual = result["metrics"].get("teammate")
    if not actual or str(Path(actual).resolve()) != ally_path:
        raise RuntimeError(f"Expected teammate {ally_path}, recorded {actual}")
    t_path = trace_path(local_out, job)
    assert result["is_complete_game"] and result["metrics"]["finished"]
    assert digest(t_path) == result["trace_sha256"]
    diag = analyze_match_trace(t_path, side=spec["side"], metrics=result["metrics"])
    spatial = analyze_forward_spatial_trace(t_path)
    return {
        "system": sys_name,
        "benchmark": "tunnel_2773_asym",
        "scheduled_ally_path": ally_path,
        "ally_sha256": ally_hash,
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
        "comp_tick_counts": trace_modes(t_path),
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
    parser.add_argument("--mode", choices=("smoke1", "quick12", "quick16", "full52", "full"), default="quick16")
    parser.add_argument("--seed-base", type=int, default=DEFAULT_SEED_BASE, help="Base seed; non-default generates fresh non-overlapping paired seeds.")
    parser.add_argument("--audit-pair", nargs=2, metavar=("SYS_A", "SYS_B"), default=None, help="Run paired flip audit on (SYS_A, SYS_B) and write paired_audit.md.")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--candidate", action="append", default=[], metavar="LABEL=PATH",
                        help="Append a central-deck candidate to the shared v1 evaluation")
    parser.add_argument("--candidate-direct", action="append", default=[], metavar="LABEL=PATH",
                        help="Central-deck candidate without intermediate waypoint replacement")
    parser.add_argument("--candidate-scoped", action="append", default=[], metavar="LABEL=PATH",
                        help="Request waypoint guidance only when entering or leaving the central region")
    parser.add_argument("--cache-index", action="store_true")
    parser.add_argument("--reuse-from", type=Path)
    parser.add_argument("--screen36", action="store_true", help="16 core games plus all 20 held-out development games")
    parser.add_argument("--screen16", action="store_true", help="16 training-pool games from full schedule")
    args = parser.parse_args()
    cached = args.cache_index or args.reuse_from is not None
    candidates = candidate_paths(args.candidate, args.systems)
    direct = candidate_paths(args.candidate_direct, [*args.systems, *candidates])
    candidates.update(direct)
    scoped = candidate_paths(args.candidate_scoped, [*args.systems, *candidates])
    candidates.update(scoped)
    projections = dict.fromkeys(candidates, "waypoint")
    projections.update(dict.fromkeys(direct, "direct"))
    projections.update(dict.fromkeys(scoped, "scoped"))
    if candidates:
        if args.systems != ["tunnel_forward_v1"]:
            parser.error("use --systems tunnel_forward_v1 with --candidate")
        args.systems.extend(candidates)

    if args.audit_pair is not None:
        sys_a, sys_b = args.audit_pair
        if sys_a == sys_b:
            raise SystemExit("--audit-pair requires two distinct systems")
        missing = [s for s in (sys_a, sys_b) if s not in args.systems]
        if missing:
            raise SystemExit(f"--audit-pair systems not in --systems: {missing}")

    out_root = args.out.resolve()
    if cached and (not candidates or (out_root.exists() and any(out_root.iterdir()))):
        parser.error("cache requires candidates and fresh output")
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    base_cfg_raw = json.loads((ROOT / "configs/radar/adaptive_cross7_engineering_fresh_v1.json").read_text(encoding="utf-8"))
    pool_path = (args.pool or (DEFAULT_POOL_2773 if DEFAULT_POOL_2773.exists() else DEFAULT_POOL_V2_PATH)).resolve()
    pool_bytes = pool_path.read_bytes()
    pool = json.loads(pool_bytes)
    base_cfg, opp_paths, ally_paths = register_pool_v2_in_config(base_cfg_raw, pool)

    if args.mode == "smoke1":
        specs = build_eval_specs(pool, "full", seed_base=args.seed_base)[:1]
    else:
        specs = build_eval_specs(pool, args.mode, seed_base=args.seed_base)
    full_schedule = specs
    if args.screen36:
        if args.mode != "full" or args.screen16:
            parser.error("--screen36 requires --mode full without --screen16")
        train = json.loads((ROOT / "configs/league/pool_2773_v2.json").read_bytes())
        seen_ids = {r["id"] for r in train["opponents"]}
        core_ids = {sp["opponent"] for sp in build_eval_specs(pool, "quick16")}
        dev_ids = {sp["opponent"] for sp in specs} - seen_ids
        if len(core_ids) != 8 or not core_ids <= seen_ids or len(dev_ids) != 10:
            parser.error("expected 8 core and 10 development opponents")
        specs = [sp for sp in specs if sp["opponent"] in core_ids | dev_ids]
        if len(specs) != 36 or len({(sp["opponent"], sp["side"]) for sp in specs}) != 36:
            parser.error("incomplete screen36 schedule")
    if args.screen16:
        if args.mode != "full":
            parser.error("--screen16 requires --mode full")
        ids = {sp["opponent"] for sp in build_eval_specs(pool, "quick16")}
        specs = [sp for sp in specs if sp["opponent"] in ids]
        if len(specs) != 16:
            parser.error("missing screen opponents")
    write(out_root / "specs.json", specs)

    ckpt_resolved = str(args.ckpt.resolve())
    ckpt_v1_resolved = str(args.ckpt_v1.resolve()) if args.ckpt_v1 is not None else None
    from rm_rl.tunnel_sentry7.runtime import TUNNEL_RUNTIME
    code_paths = [
        TUNNEL_RUNTIME / "simulation/target/release/rmuc-sim",
        TUNNEL_RUNTIME / "config/rules.json",
        TUNNEL_RUNTIME / "rmuc_arena/sdk.py",
        ROOT / "rm_rl/tunnel_sentry7/action_audit.py",
        ROOT / "rm_rl/recovery_supervisor7/boundary.py",
        ROOT / "scripts/arena/probe_sim_fidelity_asymmetric.py",
        ROOT / "rm_rl/ally_coord7/model.py",
        ROOT / "rm_rl/ally_coord7/peer_attention.py",
        Path(__file__).resolve(),
        (ROOT / "rm_rl/decision_arch7/controller.py").resolve(),
        (ROOT / "rm_rl/decision_arch7/candidates.py").resolve(),
        (ROOT / "rm_rl/tunnel_sentry7/native_router.py").resolve(),
        (ROOT / "rm_rl/tunnel_sentry7/corridor.py").resolve(),
        (ROOT / "rm_rl/tunnel_sentry7/tunnel_planner.py").resolve(),
        (ROOT / "rm_rl/continuous_tasks/env.py").resolve(),
        (ROOT / "rm_rl/tunnel_sentry7/env.py").resolve(),
        args.ckpt.resolve(),
    ]
    if args.ckpt_v1 is not None:
        code_paths.append(args.ckpt_v1.resolve())
    if candidates:
        train_pool = ROOT / "configs/league/pool_2773_v2.json"
        train_ids = {r["id"] for r in json.loads(train_pool.read_bytes())["opponents"]}
        code_paths.extend([train_pool, *(Path(v) for v in candidates.values())])
    hashes = {str(p): digest(p) for p in code_paths}
    hashes[str(pool_path)] = hashlib.sha256(pool_bytes).hexdigest()
    from rm_rl.tunnel_sentry7 import eval_cache
    for path in set(opp_paths.values()) | set(ally_paths.values()):
        hashes[str(path)] = digest(Path(path))
    sig_payload = {"runtime": "arena-1.0.0-2773", "schedule": eval_cache.fingerprint(specs), "hashes": hashes, "systems": args.systems, "model": 2773}
    if candidates:
        sig_payload.update(candidates=candidates, projections=projections, baseline=ckpt_v1_resolved or ckpt_resolved)
    if args.screen36:
        sig_payload.update(screen36=True)
    if args.seed_base != DEFAULT_SEED_BASE:
        sig_payload["seed_base"] = args.seed_base
    hits = {}
    if cached:
        from rm_rl.tunnel_sentry7.runtime import TUNNEL_RUNTIME as rt
        files = [rt / "simulation/target/release/rmuc-sim",
                 ROOT / "configs/radar/adaptive_cross7_engineering_fresh_v1.json",
                 *sorted((rt / "config").glob("*.json")), *sorted((rt / "rmuc_arena").rglob("*.py")),
                 *sorted((ROOT / "rm_rl").rglob("*.py")), Path(__file__).resolve()]
        context = dict(runtime=sig_payload["runtime"], gate=digest(ROOT / "scripts/arena/probe_sim_fidelity_asymmetric.py"), pool=digest(pool_path), seed=args.seed_base,
                       schedule=eval_cache.fingerprint(full_schedule),
                       files={str(p): digest(p) for p in files},
                       opponents={k: digest(Path(v)) for k,v in opp_paths.items()},
                       allies={k: [str(Path(v).resolve()), digest(Path(v))] for k,v in ally_paths.items()})
        weights = {k: [digest(Path(v)), projections.get(k, "legacy")]
                   for k,v in {"tunnel_forward_v1": sig_payload["baseline"], **candidates}.items()}
        if args.reuse_from:
            hits = eval_cache.reuse(args.reuse_from, context, weights, specs)
        sig_payload.update(reuse_context=context, reuse_weights=weights,
                           source=str(args.reuse_from) if args.reuse_from else None,
                           reused=sorted(hits))
    sig = hashlib.sha256(json.dumps(sig_payload, sort_keys=True).encode("utf-8")).hexdigest()
    write(
        out_root / "manifest.json",
        {"signature": sig, **sig_payload, "sentry_model": 2773, "seed_base": args.seed_base},
    )

    tasks = []
    for sys_name in args.systems:
        for spec in specs:
            if (sys_name, spec["seed"]) in hits:
                continue
            local_out = out_root / sys_name / spec["suite"] / f"{spec['opponent']}__with__{spec['teammate']}"
            local_out.mkdir(parents=True, exist_ok=True)
            write(local_out / "manifest.json", {"signature": sig, "hashes": hashes, "systems": args.systems})
            task = (base_cfg, sys_name, spec, ally_paths[spec["teammate"]], out_root, sig,
                    ckpt_resolved, ckpt_v1_resolved, candidates.get(sys_name))
            if direct or scoped:
                task += (projections.get(sys_name, "legacy"),)
            tasks.append(task)

    print(f"[EVAL-2773] Launching {len(tasks)} matches ({len(specs)}/sys, 2773 Folding Omni + Asym 7/10/14m) on {args.workers} workers...", flush=True)
    results = list(hits.values())
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_run_tunnel_game, t) for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            m, sp = rec["metrics"], rec["spatial"]
            print(
                f"[{len(results):02d}/{len(tasks)+len(hits)}] {rec['system']:20s} {rec['opponent']:23s} ({rec['side']:4s}): "
                f"win={int(m['win'])} dmg={m['damage_dealt']:5.0f} d={m['deaths']} "
                f"eh={sp['enemy_half_pct']:4.1f}% mid={sp['lane_mid_pct']:4.1f}% maxX={rec['diagnostics']['pos_x_max']:5.2f}m pk={sp['pocket_pct']:4.1f}%",
                flush=True,
            )

    results.sort(key=lambda r: (args.systems.index(r["system"]), r["opponent"], r["side"]))
    eval_cache.index_rows(specs, args.systems, results)
    if any(row["metrics"].get(role + "_action_audit", {}).get("unknown", 0)
           for row in results for role in ("ally", "enemy")):
        write(out_root / "unscored.json", results)
        raise ValueError("Unconfirmed targets: audit only, no ranking or cache")
    elapsed = time.monotonic() - t0
    write(out_root / "throughput.json", dict(workers=args.workers, fresh=len(tasks),
          reused=len(hits), wall_s=elapsed, seconds_per_new_game=elapsed/len(tasks) if tasks else None))
    write(out_root / "episodes.json", results)
    if cached:
        eval_cache.seal(out_root)
    wall = time.monotonic() - t0
    report_md = render_report(results, args.systems, wall)
    if candidates:
        development, table = development_report(results, candidates, train_ids)
        write(out_root / "development.json", development)
        # Legacy renderer has a fixed 28-game title and seven-teammate scope.
        body = report_md.partition("| System |")[2]
        report_md = (f"# Arena 2027 开发集配对评测 · 每系统 {len(specs)} 局\n\n"
                     f"共 {len(results)} 局，{len({r['teammate'] for r in specs})} 名队友，"
                     f"耗时 {wall:.1f} 秒。仅仿真，实机未验证。\n\n"
                     + "候选投影（waypoint 含近路点，direct 仅保留有效点投影，scoped 按中央区域引导）"
                     + "、".join(f"{k}={v}" for k, v in projections.items()) + "\n\n"
                     + table + "\n\n| System |" + body)
    (out_root / "REPORT.md").write_text(report_md, encoding="utf-8")
    if args.audit_pair is not None:
        write_paired_audit(out_root, results, args.audit_pair[0], args.audit_pair[1])
        print(f"[EVAL-2773] Paired audit written -> {out_root / 'paired_audit.md'}", flush=True)
    print(f"\n[EVAL-2773] Complete in {wall:.1f}s -> {out_root / 'REPORT.md'}\n", flush=True)
    print(report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
