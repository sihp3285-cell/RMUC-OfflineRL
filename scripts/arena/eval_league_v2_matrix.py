"""Professional 28-Match League v2 Cross-Matrix Benchmark (Anti-Pocket × Diverse Teammates × Expanded 2027 × Sim2Real).

Evaluates any combination of systems (`baseline_8192_stable`, `D_full_7p`, `mdn_v4_final`, `mdn_v4_best`)
with identical seeds, paired red/blue sides, 7m ground-only weapon certification, and BOTH match KPIs
and forward-pressing / spatial-diversity / pocket-vulnerability diagnostics.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from rm_rl.ally_coord7.controller import AllyCoordMDNController
from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.decision_arch7.controller import DEFAULT_MDN_V4_BEST, DEFAULT_MDN_V4_FINAL, DecisionArchController
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.league_v2.pool import load_pool_v2, register_pool_v2_in_config
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.radar_stability.policy import StableController
from rm_rl.realism_eval7.diagnostics import analyze_match_trace
from rm_rl.recovery_supervisor7 import run as native
from rm_rl.tactical_mdn7.pretrained_mdn import PretrainedMDNController
from scripts.arena.run_realism_eval7 import Sim2RealArena
from scripts.arena.validate_radar_resilience import trace_path


def build_matrix_v2_specs(seed_base: int = 23171000) -> list[dict]:
    """Build deterministic 28-match (14 paired red/blue) League v2 Cross-Matrix specs."""
    pairs = [
        # Block 1: Anti-Pocket Exploiters vs Standard Teammate (6 matches)
        ("B1_anti_pocket", "pocket_punisher_focus", "strategy3_baseline", "reference", False),
        ("B1_anti_pocket", "pocket_pincer_flank", "strategy3_baseline", "reference", False),
        ("B1_anti_pocket", "anti_camp_kite", "strategy3_baseline", "reference", False),
        # Block 2: Cross-Teammate Synergy Matrix (10 matches — 5 distinct ally styles!)
        ("B2_cross_ally", "opus_guard", "aggressive_wingman_ally", "reference", False),
        ("B2_cross_ally", "gpt61_2027_control", "gemini38_2027_blitz", "reference", False),
        ("B2_cross_ally", "pocket_punisher_focus", "gpt61_2027_pressure", "reference", False),
        ("B2_cross_ally", "opus_assault", "dsv41_1017_pair_omni", "reference", False),
        ("B2_cross_ally", "anti_camp_kite", "deepseek_flash_2027_anchor", "reference", False),
        # Block 3: Expanded Built-in RMUC 2027 Archetypes (8 matches)
        ("B3_expanded_2027", "gpt61_2027_pressure", "strategy3_baseline", "reference", False),
        ("B3_expanded_2027", "dsv41_1017_sentry", "strategy3_baseline", "reference", False),
        ("B3_expanded_2027", "dsv41_1017_heavy", "strategy3_baseline", "reference", False),
        ("B3_expanded_2027", "gemini38_2027_blitz", "strategy3_baseline", "reference", False),
        # Block 4: Combined Sim2Real + Anti-Pocket + Teammate Stress (4 matches)
        ("B4_sim2real_pocket", "pocket_punisher_focus", "weak_passive_ally", "wireless_delay", True),
        ("B4_sim2real_pocket", "pocket_pincer_flank", "aggressive_wingman_ally", "referee_degraded", True),
    ]
    specs = []
    idx = 0
    for block, opp, ally, link, ch_pert in pairs:
        for side in ("red", "blue"):
            specs.append({
                "suite": block,
                "opponent": opp,
                "teammate": ally,
                "link": link,
                "chassis_perturb": ch_pert,
                "side": side,
                "seed": seed_base + idx * 101,
            })
            idx += 1
    return specs


def analyze_forward_spatial_trace(t_path: Path) -> dict:
    """Compute forward-pressing depth, lane diversity, pocket dependency & pocket trade ratio."""
    xs, ys = [], []
    pocket_ticks, out_ticks = 0, 0
    pocket_dmg_dealt, out_dmg_dealt = 0.0, 0.0
    pocket_hp_taken, out_hp_taken = 0.0, 0.0
    deaths_in_pocket, deaths_total = 0, 0
    prev_hp, prev_dmg = None, None
    with gzip.open(t_path, "rt", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            fr = json.loads(line)
            pos = fr.get("position")
            if not pos:
                continue
            px, py = float(pos[0]), float(pos[1])
            in_pocket = (9.0 <= px <= 13.5 and py <= 5.0)
            hp = float(fr.get("hp", 0.0))
            dmg = float(fr.get("damage", 0.0))
            if fr.get("alive", True):
                xs.append(px)
                ys.append(py)
                if in_pocket:
                    pocket_ticks += 1
                else:
                    out_ticks += 1
            if prev_hp is not None:
                if hp < prev_hp:
                    loss = prev_hp - hp
                    if in_pocket:
                        pocket_hp_taken += loss
                    else:
                        out_hp_taken += loss
                if dmg > prev_dmg:
                    gain = dmg - prev_dmg
                    if in_pocket:
                        pocket_dmg_dealt += gain
                    else:
                        out_dmg_dealt += gain
                if prev_hp > 0 and hp <= 0:
                    deaths_total += 1
                    if in_pocket:
                        deaths_in_pocket += 1
            prev_hp, prev_dmg = hp, dmg

    if not xs:
        return {
            "enemy_half_pct": 0.0, "deep_enemy_pct": 0.0, "p90_x": 0.0, "max_x": 0.0,
            "pocket_pct": 0.0, "lane_lo_pct": 0.0, "lane_mid_pct": 0.0, "lane_up_pct": 0.0,
            "hp_taken_total": 0.0, "hp_taken_in_pocket": 0.0, "dmg_dealt_in_pocket": 0.0,
            "pocket_trade_ratio": 0.0, "deaths_in_pocket": 0, "deaths_total": 0,
        }
    xa, ya = np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)
    return {
        "enemy_half_pct": round(float(np.mean(xa >= 14.0) * 100.0), 2),
        "deep_enemy_pct": round(float(np.mean(xa >= 17.0) * 100.0), 2),
        "p90_x": round(float(np.percentile(xa, 90)), 2),
        "max_x": round(float(np.max(xa)), 2),
        "pocket_pct": round(float(np.mean((xa >= 9.0) & (xa <= 13.5) & (ya <= 5.0)) * 100.0), 2),
        "lane_lo_pct": round(float(np.mean(ya < 5.0) * 100.0), 2),
        "lane_mid_pct": round(float(np.mean((ya >= 5.0) & (ya < 8.5)) * 100.0), 2),
        "lane_up_pct": round(float(np.mean(ya >= 8.5) * 100.0), 2),
        "hp_taken_total": round(float(pocket_hp_taken + out_hp_taken), 1),
        "hp_taken_in_pocket": round(float(pocket_hp_taken), 1),
        "dmg_dealt_in_pocket": round(float(pocket_dmg_dealt), 1),
        "pocket_trade_ratio": round(float(pocket_dmg_dealt / max(pocket_hp_taken, 1.0)), 2),
        "deaths_in_pocket": int(deaths_in_pocket),
        "deaths_total": int(deaths_total),
    }


def run_matrix_game(
    base_config: dict,
    system_name: str,
    spec: dict,
    ally_path: str,
    out_root: Path,
    signature: str,
    ally_ckpt_map: dict[str, str] | None = None,
) -> dict:
    torch.set_num_threads(1)
    suite = spec["suite"]
    local_out = out_root / system_name / suite / f"{spec['opponent']}__with__{spec['teammate']}"
    local_out.mkdir(parents=True, exist_ok=True)
    local_cfg = dict(
        base_config,
        output=str(local_out),
        opponents={spec["opponent"]: base_config["opponents"][spec["opponent"]]},
    )
    job = {"opponent": spec["opponent"], "seed": spec["seed"], "side": spec["side"]}
    policies = []

    def make_adapter(sensor_cfg, side, seed):
        return LinkAdapter(sensor_cfg, side, seed, links=scenario(spec["link"]))

    def make_controller(cfg, return_enabled, route_enabled):
        if system_name == "baseline_8192_stable":
            ctrl = StableController(cfg, return_enabled=return_enabled, route_enabled=route_enabled)
        elif system_name in ("D_full_7p", "D_full_7p_v2", "D_full_7p_v3", "D_full_7p_v4", "D_forward_core_7p"):
            ctrl = DecisionArchController(cfg, group=system_name)
        elif system_name == "mdn_v4_final":
            ctrl = PretrainedMDNController(cfg, DEFAULT_MDN_V4_FINAL, return_enabled=return_enabled, route_enabled=route_enabled)
        elif system_name == "mdn_v4_best":
            ctrl = PretrainedMDNController(cfg, DEFAULT_MDN_V4_BEST, return_enabled=return_enabled, route_enabled=route_enabled)
        elif ally_ckpt_map and system_name in ally_ckpt_map:
            use_cg = "forward_core" in system_name
            ctrl = AllyCoordMDNController(cfg, ally_ckpt_map[system_name], return_enabled=return_enabled, route_enabled=route_enabled, corridor_guard=use_cg)
        else:
            raise ValueError(f"Unknown system_name: {system_name}")
        policies.append(ctrl)
        return ctrl

    def make_env(cfg):
        return Sim2RealArena(
            cfg,
            chassis_perturb=bool(spec["chassis_perturb"]),
            ally_path=ally_path,
        )

    def attach(env, cfg):
        env.planner = Planner(env.guard, env.side, cfg["lineup"]["7"])
        env.execution_counts = Counter()

    job_sig = hashlib.sha256(
        json.dumps({"sig": signature, "system": system_name, "spec": spec}, sort_keys=True).encode("utf-8")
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
        "system": system_name,
        "benchmark": "league_v2_matrix28",
        "suite": suite,
        "opponent": spec["opponent"],
        "teammate": spec["teammate"],
        "link": spec["link"],
        "chassis_perturb": spec["chassis_perturb"],
        "seed": spec["seed"],
        "side": spec["side"],
        "trace_path": str(t_path),
        "trace_sha256": result["trace_sha256"],
        "wall_s": round(float(result["wall_s"]), 2),
        "metrics": result["metrics"],
        "diagnostics": diag,
        "spatial": spatial,
    }


def _worker(args: tuple) -> dict:
    return run_matrix_game(*args)


def summarize_records(recs: list[dict]) -> dict:
    n = len(recs)
    if n == 0:
        return {}
    wins = sum(1 for r in recs if r["metrics"].get("win"))
    avg_dmg = float(np.mean([r["metrics"].get("damage_dealt", 0.0) for r in recs]))
    avg_dpm = float(np.mean([r["metrics"].get("damage_dealt_per_alive_min", 0.0) for r in recs]))
    deaths = sum(int(r["metrics"].get("deaths", 0)) for r in recs)
    foe_ctrl = float(np.mean([r["metrics"].get("enemy_control_fraction", 0.0) * 100.0 for r in recs]))
    ent = float(np.mean([r["diagnostics"].get("spatial_entropy_bits", 0.0) for r in recs]))
    sp = [r["spatial"] for r in recs]
    p_dmg = sum(s["dmg_dealt_in_pocket"] for s in sp)
    p_hp = sum(s["hp_taken_in_pocket"] for s in sp)
    return {
        "n": n,
        "wins": wins,
        "win_pct": wins / n * 100.0,
        "avg_dmg": avg_dmg,
        "dpm": avg_dpm,
        "deaths": deaths,
        "foe_ctrl": foe_ctrl,
        "entropy": ent,
        "enemy_half_pct": float(np.mean([s["enemy_half_pct"] for s in sp])),
        "p90_x": float(np.mean([s["p90_x"] for s in sp])),
        "pocket_pct": float(np.mean([s["pocket_pct"] for s in sp])),
        "lane_lo": float(np.mean([s["lane_lo_pct"] for s in sp])),
        "lane_mid": float(np.mean([s["lane_mid_pct"] for s in sp])),
        "lane_up": float(np.mean([s["lane_up_pct"] for s in sp])),
        "pocket_trade": p_dmg / max(p_hp, 1.0),
        "hp_taken_avg": float(np.mean([s["hp_taken_total"] for s in sp])),
        "deaths_in_pocket": sum(s["deaths_in_pocket"] for s in sp),
    }


def render_report(all_recs: list[dict], systems: list[str], wall_s: float) -> str:
    lines = [
        "# League v2 Cross-Matrix Benchmark Report (28 Matches / System)",
        "",
        f"- Wall Time: `{wall_s:.1f}s` | Total Matches: `{len(all_recs)}`",
        "- Scope: Arena 2027 7m ground-only simulation across Anti-Pocket Exploiters, 7 Diverse Teammate Styles, Expanded Built-in 2027 AIs & Sim2Real Stress (Real robot: **未验证**).",
        "",
        "## 1. Overall 28-Match Summary (Strength + Forward-Pressing & Spatial Diversity)",
        "",
        "| System | Win Rate | Avg Dmg | DPM | Deaths | FoeCtrl | EnemyHalf% | p90_X | Pocket% | Lanes(Lo/Mid/Up) | Entropy | Pocket Trade |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ]
    for s in systems:
        st = summarize_records([r for r in all_recs if r["system"] == s])
        lines.append(
            f"| `{s}` | **{st['win_pct']:.1f}% ({st['wins']}/{st['n']})** | {st['avg_dmg']:.1f} | {st['dpm']:.1f} | "
            f"{st['deaths']} ({st['deaths_in_pocket']}p) | {st['foe_ctrl']:.1f}% | {st['enemy_half_pct']:.1f}% | "
            f"{st['p90_x']:.2f}m | {st['pocket_pct']:.1f}% | {st['lane_lo']:.0f}/{st['lane_mid']:.0f}/{st['lane_up']:.0f}% | "
            f"{st['entropy']:.2f}b | {st['pocket_trade']:.2f} |"
        )

    blocks = sorted({r["suite"] for r in all_recs})
    lines.extend(["", "## 2. Breakdown by Matrix Block", ""])
    for blk in blocks:
        lines.append(f"### {blk}")
        lines.append("| System | Win Rate | Avg Dmg | DPM | Deaths | FoeCtrl | EnemyHalf% | Pocket% | Pocket Trade | Avg HP Taken |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for s in systems:
            st = summarize_records([r for r in all_recs if r["system"] == s and r["suite"] == blk])
            lines.append(
                f"| `{s}` | {st['win_pct']:.1f}% ({st['wins']}/{st['n']}) | {st['avg_dmg']:.1f} | {st['dpm']:.1f} | "
                f"{st['deaths']} ({st['deaths_in_pocket']}p) | {st['foe_ctrl']:.1f}% | {st['enemy_half_pct']:.1f}% | "
                f"{st['pocket_pct']:.1f}% | {st['pocket_trade']:.2f} | {st['hp_taken_avg']:.0f} |"
            )
        lines.append("")

    lines.extend(["## 3. Matchup-by-Matchup Details", ""])
    lines.append("| Block | Opponent | Teammate | Link | " + " | ".join(f"`{s}`" for s in systems) + " |")
    lines.append("|---|---|---|---|" + "|".join(["---"] * len(systems)) + "|")
    matchups = []
    seen = set()
    for r in all_recs:
        key = (r["suite"], r["opponent"], r["teammate"], r["link"])
        if key not in seen:
            seen.add(key)
            matchups.append(key)
    for blk, opp, ally, link in matchups:
        cells = []
        for s in systems:
            sub = [r for r in all_recs if r["system"] == s and r["suite"] == blk and r["opponent"] == opp and r["teammate"] == ally and r["link"] == link]
            st = summarize_records(sub)
            cells.append(f"{st['wins']}/{st['n']} ({st['avg_dmg']:.0f}d, {st['deaths']}k, pk={st['pocket_pct']:.0f}%, tr={st['pocket_trade']:.1f})")
        lines.append(f"| {blk} | `{opp}` | `{ally}` | `{link}` | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--systems", nargs="+", default=["baseline_8192_stable", "D_full_7p"])
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed-base", type=int, default=23171000)
    parser.add_argument("--ally-ckpt", action="append", default=[], help="Register custom AllyCoordMDN checkpoint as `name=path/to/ckpt.pt`.")
    parser.add_argument("--aggregate-only", action="store_true", help="Aggregate existing completed result.json + traces on disk without re-running.")
    args = parser.parse_args()

    ally_ckpt_map: dict[str, str] = {}
    for item in args.ally_ckpt:
        k, v = item.split("=", 1)
        ally_ckpt_map[k] = str(Path(v).resolve())

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    base_cfg_raw = json.loads((ROOT / "configs/radar/adaptive_cross7_engineering_fresh_v1.json").read_text(encoding="utf-8"))
    pool = load_pool_v2()
    base_cfg, _, ally_paths = register_pool_v2_in_config(base_cfg_raw, pool)

    specs = build_matrix_v2_specs(seed_base=args.seed_base)
    write(out_root / "matrix_specs.json", specs)

    if args.aggregate_only:
        results = []
        for sys_name in args.systems:
            for spec in specs:
                local_out = out_root / sys_name / spec["suite"] / f"{spec['opponent']}__with__{spec['teammate']}"
                job = {"opponent": spec["opponent"], "seed": spec["seed"], "side": spec["side"]}
                t_path = trace_path(local_out, job)
                res_path = t_path.parent / "result.json"
                if not res_path.exists() or not t_path.exists():
                    raise FileNotFoundError(f"Missing completed match output: {res_path}")
                result = json.loads(res_path.read_text(encoding="utf-8"))
                assert result["is_complete_game"] and result["metrics"]["finished"]
                assert digest(t_path) == result["trace_sha256"]
                diag = analyze_match_trace(t_path, side=spec["side"], metrics=result["metrics"])
                spatial = analyze_forward_spatial_trace(t_path)
                results.append({
                    "system": sys_name,
                    "benchmark": "league_v2_matrix28",
                    "suite": spec["suite"],
                    "opponent": spec["opponent"],
                    "teammate": spec["teammate"],
                    "link": spec["link"],
                    "chassis_perturb": spec["chassis_perturb"],
                    "seed": spec["seed"],
                    "side": spec["side"],
                    "trace_path": str(t_path),
                    "trace_sha256": result["trace_sha256"],
                    "wall_s": round(float(result["wall_s"]), 2),
                    "metrics": result["metrics"],
                    "diagnostics": diag,
                    "spatial": spatial,
                })
        write(out_root / "episodes.json", results)
        wall_s = time.monotonic() - t0
        report = render_report(results, args.systems, wall_s)
        (out_root / "REPORT.md").write_text(report, encoding="utf-8")
        print(f"\n[AGGREGATED {len(results)} MATCHES] Saved -> {out_root / 'REPORT.md'} ({wall_s:.1f}s)\n", flush=True)
        print(report)
        return

    code_paths = [Path(__file__).resolve(), ROOT / "configs/league/pool_v2.json"]
    hashes = {str(p): digest(p) for p in code_paths}
    sig = hashlib.sha256(json.dumps({"hashes": hashes, "systems": args.systems}, sort_keys=True).encode("utf-8")).hexdigest()
    write(out_root / "manifest.json", {"signature": sig, "hashes": hashes, "systems": args.systems})

    tasks = []
    for sys_name in args.systems:
        for spec in specs:
            local_out = out_root / sys_name / spec["suite"] / f"{spec['opponent']}__with__{spec['teammate']}"
            local_out.mkdir(parents=True, exist_ok=True)
            write(local_out / "manifest.json", {"signature": sig, "hashes": hashes, "systems": args.systems})
            tasks.append((base_cfg, sys_name, spec, ally_paths[spec["teammate"]], out_root, sig, ally_ckpt_map))

    print(f"[League-v2 Matrix] Launching {len(tasks)} full matches across {args.workers} workers...", flush=True)
    results = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            m, sp = rec["metrics"], rec["spatial"]
            print(
                f"[{len(results):02d}/{len(tasks)}] {rec['system']:20s} {rec['suite']:18s} "
                f"{rec['opponent']:22s} +{rec['teammate'][:14]:14s} ({rec['side']:4s}): "
                f"win={int(m['win'])} dmg={m['damage_dealt']:5.0f} d={m['deaths']} "
                f"eh={sp['enemy_half_pct']:4.1f}% pk={sp['pocket_pct']:4.1f}% tr={sp['pocket_trade_ratio']:4.1f}",
                flush=True,
            )

    results.sort(key=lambda r: (args.systems.index(r["system"]), r["suite"], r["seed"]))
    write(out_root / "episodes.json", results)
    wall_s = time.monotonic() - t0
    report = render_report(results, args.systems, wall_s)
    (out_root / "REPORT.md").write_text(report, encoding="utf-8")
    print(f"\n[DONE] Saved to {out_root / 'REPORT.md'} ({wall_s:.1f}s)\n", flush=True)
    print(report)


if __name__ == "__main__":
    main()
