"""Full 24-Opponent Pool Verification Benchmark (48 paired red/blue full 420s matches / system).

Evaluates any combination of systems (`baseline_8192_stable`, `D_full_7p`, `D_full_7p_v3`, etc.)
against EVERY SINGLE ONE of the 24 strictly unique SHA256 opponents in `configs/league/pool_v2.json`,
rotating across diverse teammate archetypes and reporting:
  1. Overall 48-match (All-24) and 46-match (Active-23, excluding passive `dsv41_2027_control`) tables;
  2. Breakdown across all 4 League tiers (`base_strong`, `expanded_builtin`, `historical_exploiter`, `anti_pocket_exploiter`);
  3. Full Strength + Forward-Pressing & Spatial Diversity KPIs + SHA256 trace verification.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time

from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.league_v2.pool import load_pool_v2, register_pool_v2_in_config
from scripts.arena.eval_league_v2_matrix import (
    _worker,
    analyze_forward_spatial_trace,
    render_report,
    summarize_records,
)
from rm_rl.realism_eval7.diagnostics import analyze_match_trace
from scripts.arena.validate_radar_resilience import trace_path


# Deterministic diverse teammate assignment rotating across our 8 verified teammate archetypes
ALLY_ROTATION = (
    "strategy3_baseline",
    "aggressive_wingman_ally",
    "gemini38_2027_blitz",
    "gpt61_2027_pressure",
    "dsv41_1017_pair_omni",
    "deepseek_flash_2027_anchor",
    "strategy3_baseline",
    "weak_passive_ally",
)


def build_full_pool24_specs(pool: dict, seed_base: int = 24171000, diverse_allies: bool = True) -> list[dict]:
    """Build 48 paired (red/blue) full-match specs covering all 24 unique opponents in `pool_v2.json`."""
    specs = []
    idx = 0
    for opp_idx, opp in enumerate(pool["opponents"]):
        ally_id = ALLY_ROTATION[opp_idx % len(ALLY_ROTATION)] if diverse_allies else "strategy3_baseline"
        # Apply realistic wireless_delay + chassis_perturb on 4 of the 24 opponents (16.7% Sim2Real stress)
        sim2real = (opp_idx % 6 == 5)
        link = "wireless_delay" if sim2real else "reference"
        for side in ("red", "blue"):
            specs.append({
                "suite": opp["tier"],
                "opponent": opp["id"],
                "teammate": ally_id,
                "link": link,
                "chassis_perturb": sim2real,
                "side": side,
                "seed": seed_base + idx * 101,
            })
            idx += 1
    return specs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--systems", nargs="+", default=["baseline_8192_stable", "D_full_7p_v3"])
    parser.add_argument("--workers", type=int, default=14)
    parser.add_argument("--seed-base", type=int, default=24171000)
    parser.add_argument("--standard-ally-only", action="store_true", help="Use strategy3_baseline teammate for all 48 matches.")
    parser.add_argument("--ally-ckpt", action="append", default=[])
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

    specs = build_full_pool24_specs(pool, seed_base=args.seed_base, diverse_allies=not args.standard_ally_only)
    write(out_root / "pool24_specs.json", specs)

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

    print(f"[FULL-POOL-24] Launching {len(tasks)} full matches ({len(specs)}/system across all 24 opponents) on {args.workers} workers...", flush=True)
    results = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            rec["benchmark"] = "full_pool24_48"
            results.append(rec)
            m, sp = rec["metrics"], rec["spatial"]
            print(
                f"[{len(results):02d}/{len(tasks)}] {rec['system']:20s} {rec['suite']:21s} "
                f"{rec['opponent']:26s} +{rec['teammate'][:12]:12s} ({rec['side']:4s}): "
                f"win={int(m['win'])} dmg={m['damage_dealt']:5.0f} d={m['deaths']} "
                f"eh={sp['enemy_half_pct']:4.1f}% pk={sp['pocket_pct']:4.1f}%",
                flush=True,
            )

    results.sort(key=lambda r: (args.systems.index(r["system"]), r["suite"], r["seed"]))
    write(out_root / "episodes.json", results)
    wall_s = time.monotonic() - t0
    report = render_report(results, args.systems, wall_s)

    # Append Active-23 summary (excluding passive 0-damage dsv41_2027_control)
    active_recs = [r for r in results if r["opponent"] != "dsv41_2027_control"]
    extra = [
        "",
        "## 4. Active-23 Summary (Excluding Passive 0-Damage `dsv41_2027_control`, 46 Matches / System)",
        "",
        "| System | Win Rate | Avg Dmg | DPM | Deaths | FoeCtrl | EnemyHalf% | p90_X | Pocket% | Lanes(Lo/Mid/Up) | Entropy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for s in args.systems:
        st = summarize_records([r for r in active_recs if r["system"] == s])
        extra.append(
            f"| `{s}` | **{st['win_pct']:.1f}% ({st['wins']}/{st['n']})** | {st['avg_dmg']:.1f} | {st['dpm']:.1f} | "
            f"{st['deaths']} ({st['deaths_in_pocket']}p) | {st['foe_ctrl']:.1f}% | {st['enemy_half_pct']:.1f}% | "
            f"{st['p90_x']:.2f}m | {st['pocket_pct']:.1f}% | {st['lane_lo']:.0f}/{st['lane_mid']:.0f}/{st['lane_up']:.0f}% | {st['entropy']:.2f}b |"
        )
    full_report = report + "\n" + "\n".join(extra) + "\n"
    (out_root / "REPORT.md").write_text(full_report, encoding="utf-8")
    print(f"\n[DONE] Saved Full-Pool-24 Report -> {out_root / 'REPORT.md'} ({wall_s:.1f}s)\n", flush=True)
    print(full_report)


if __name__ == "__main__":
    main()
