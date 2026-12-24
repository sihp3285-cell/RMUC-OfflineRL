"""Run the RMUC 2027 Realism & Anti-Comfort-Zone Stress-Test Suite on frozen 8192+Repair (StableController).

Evaluates three paired suites (Red & Blue mirrored seeds):
- Suite A (`suite_a_familiar_ai`): Built-in familiar Arena rule AIs (`opus_guard`, `step5_2027_echo`), nominal link & ally.
- Suite B (`suite_b_diverse_ood`): 3 anti-comfort-zone tactical archetypes (`turtle_lead_control`,
  `wolfpack_anti_sentry`, `split_feint_outpost`) + 1 real RMUC 2026 tournament shadow team (`shadow_human_2026`).
- Suite C (`suite_c_sim2real_stress`): Compound decision-level Sim2Real perturbations
  (`wireless_delay` packet loss/jitter + `SentryChassisPerturbation` speed/lag/yaw damping + `weak_passive_ally`).
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import ROOT, digest, write
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.radar_stability.policy import StableController
from rm_rl.realism_eval7.archetypes import generate_strategies
from rm_rl.realism_eval7.diagnostics import analyze_match_trace, summarize_suite
from rm_rl.realism_eval7.perturbations import SentryChassisPerturbation
from rm_rl.realism_eval7.shadow_extract import DEFAULT_GAME_ID, DEFAULT_SQLITE, extract_shadow_trace
from rm_rl.realism_eval7.visualize import render_diagnostic_figures
from rm_rl.recovery_supervisor7 import run as native
from rm_rl.specialist7 import runtime as spec_runtime
from scripts.arena.validate_radar_resilience import trace_path
from scripts.arena.validate_radar_stability import ReadinessArena

REFERENCE_PLAN = ROOT / "rm_runs/sentryweave_paired_arena_20261124/plan.json"


SUITE_JOBS = [
    # Suite A: In-Distribution Familiar Built-in AIs (4 paired matches)
    {"suite": "suite_a_familiar_ai", "opponent": "opus_guard", "seed": 26121410, "side": "red", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_a_familiar_ai", "opponent": "opus_guard", "seed": 26121410, "side": "blue", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_a_familiar_ai", "opponent": "step5_2027_echo", "seed": 26121420, "side": "red", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_a_familiar_ai", "opponent": "step5_2027_echo", "seed": 26121420, "side": "blue", "link": "reference", "chassis_perturb": False, "weak_ally": False},

    # Suite B: Anti-Comfort-Zone Archetypes + RMUC 2026 Real Human Shadow (8 paired matches)
    {"suite": "suite_b_diverse_ood", "opponent": "turtle_lead_control", "seed": 26121430, "side": "red", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_b_diverse_ood", "opponent": "turtle_lead_control", "seed": 26121430, "side": "blue", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_b_diverse_ood", "opponent": "wolfpack_anti_sentry", "seed": 26121440, "side": "red", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_b_diverse_ood", "opponent": "wolfpack_anti_sentry", "seed": 26121440, "side": "blue", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_b_diverse_ood", "opponent": "split_feint_outpost", "seed": 26121450, "side": "red", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_b_diverse_ood", "opponent": "split_feint_outpost", "seed": 26121450, "side": "blue", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_b_diverse_ood", "opponent": "shadow_human_2026", "seed": 26121460, "side": "red", "link": "reference", "chassis_perturb": False, "weak_ally": False},
    {"suite": "suite_b_diverse_ood", "opponent": "shadow_human_2026", "seed": 26121460, "side": "blue", "link": "reference", "chassis_perturb": False, "weak_ally": False},

    # Suite C: Decision-Level Sim2Real Compound Stress (Wireless Delay/Loss + Chassis Lag/Slip + Weak Ally, 6 paired matches)
    {"suite": "suite_c_sim2real_stress", "opponent": "turtle_lead_control", "seed": 26121430, "side": "red", "link": "wireless_delay", "chassis_perturb": True, "weak_ally": True},
    {"suite": "suite_c_sim2real_stress", "opponent": "turtle_lead_control", "seed": 26121430, "side": "blue", "link": "wireless_delay", "chassis_perturb": True, "weak_ally": True},
    {"suite": "suite_c_sim2real_stress", "opponent": "wolfpack_anti_sentry", "seed": 26121440, "side": "red", "link": "wireless_delay", "chassis_perturb": True, "weak_ally": True},
    {"suite": "suite_c_sim2real_stress", "opponent": "wolfpack_anti_sentry", "seed": 26121440, "side": "blue", "link": "wireless_delay", "chassis_perturb": True, "weak_ally": True},
    {"suite": "suite_c_sim2real_stress", "opponent": "shadow_human_2026", "seed": 26121460, "side": "red", "link": "wireless_delay", "chassis_perturb": True, "weak_ally": True},
    {"suite": "suite_c_sim2real_stress", "opponent": "shadow_human_2026", "seed": 26121460, "side": "blue", "link": "wireless_delay", "chassis_perturb": True, "weak_ally": True},
]


class Sim2RealArena(ReadinessArena):
    """Extends ReadinessArena with optional lower-level sentry chassis perturbation & custom ally strategy."""

    def __init__(self, c, chassis_perturb: bool = False, ally_path: str | None = None):
        super().__init__(c)
        self._enable_chassis_perturb = chassis_perturb
        self._custom_ally_path = ally_path
        self.chassis_perturber: SentryChassisPerturbation | None = None

    def fresh_strategies(self):
        super().fresh_strategies()
        if self._custom_ally_path and self._custom_ally_path not in self.runners:
            from rm_rl.waypoint.research_run import CheckedRunner
            from rm_rl.specialist7.weapons import install
            sdk = str(Path(self.c["app"]) / "rmuc_arena")
            runner = CheckedRunner(self._custom_ally_path, sdk)
            install(runner.module)
            self.runners[self._custom_ally_path] = runner

    def reset(self, seed, side, phase="full", **kwargs):
        if self._custom_ally_path:
            kwargs["teammate"] = self._custom_ally_path
        row = super().reset(seed, side, phase, **kwargs)
        if self._enable_chassis_perturb:
            self.chassis_perturber = SentryChassisPerturbation(side=side, seed=seed)
            self.executor.module.drive = self.chassis_perturber.wrap_drive(self.executor.module.drive)
        return row


def execute_one_job(base_config: dict, spec: dict, ally_weak_path: str, out_root: Path, signature: str) -> dict:
    """Run a single 420s full match under the requested opponent, link profile, chassis & ally settings."""
    torch.set_num_threads(1)
    suite = spec["suite"]
    local_out = out_root / suite
    local_cfg = dict(base_config, output=str(local_out))
    if spec["weak_ally"]:
        local_cfg["baseline_teammate_note"] = "weak_passive_ally"

    job = {"opponent": spec["opponent"], "seed": spec["seed"], "side": spec["side"]}
    sensors = []
    envs = []

    def make_adapter(sensor_cfg, side, seed):
        s = LinkAdapter(sensor_cfg, side, seed, links=scenario(spec["link"]))
        sensors.append(s)
        return s

    def make_controller(cfg, return_enabled, route_enabled):
        return StableController(cfg, return_enabled, route_enabled)

    def make_env(cfg):
        e = Sim2RealArena(
            cfg,
            chassis_perturb=bool(spec["chassis_perturb"]),
            ally_path=ally_weak_path if spec["weak_ally"] else None,
        )
        envs.append(e)
        return e

    def attach(env, cfg):
        env.planner = Planner(env.guard, env.side, cfg["lineup"]["7"])
        env.execution_counts = Counter()

    job_sig = hashlib.sha256(
        json.dumps({"base_sig": signature, "spec": spec}, sort_keys=True).encode("utf-8")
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
    perturbed_ticks = envs[0].chassis_perturber.perturbed_ticks if (envs and envs[0].chassis_perturber) else 0

    return {
        "suite": suite,
        "opponent": spec["opponent"],
        "seed": spec["seed"],
        "side": spec["side"],
        "link_profile": spec["link"],
        "chassis_perturb": spec["chassis_perturb"],
        "weak_ally": spec["weak_ally"],
        "perturbed_drive_ticks": perturbed_ticks,
        "transport_audit": sensors[0].audit() if sensors else {},
        "trace_path": str(t_path),
        "trace_sha256": result["trace_sha256"],
        "wall_s": round(float(result["wall_s"]), 2),
        "metrics": result["metrics"],
        "diagnostics": diag,
    }


def run_smoke(base_config: dict, weak_ally_path: str):
    """Fast 14-step closed-loop verification across every new opponent archetype and Sim2Real perturbation."""
    checks = [
        ("turtle_lead_control", "reference", False, False),
        ("wolfpack_anti_sentry", "reference", False, False),
        ("split_feint_outpost", "reference", False, False),
        ("shadow_human_2026", "wireless_delay", True, True),
    ]
    for opp, link_name, ch_p, w_ally in checks:
        def make_adapter(sensor_cfg, side, seed):
            return LinkAdapter(sensor_cfg, side, seed, links=scenario(link_name))

        with patch.object(arena_env, "ProtocolAdapter", make_adapter):
            env = Sim2RealArena(base_config, chassis_perturb=ch_p, ally_path=weak_ally_path if w_ally else None)
            policy = StableController(base_config, return_enabled=True, route_enabled=False)
            try:
                row = env.reset(26121499, "red", "full", family="full", opponent=opp, horizon=14)
                env.planner = Planner(env.guard, env.side, base_config["lineup"]["7"])
                env.execution_counts = Counter()
                steps = 0
                while not row.get("done", False):
                    goal = policy.predict(env, row)
                    assert goal is None or (len(goal) == 2 and np.isfinite(goal).all())
                    row = env.step(goal, trace=True)
                    steps += 1
                if ch_p:
                    assert env.chassis_perturber is not None and env.chassis_perturber.perturbed_ticks > 0
                print(
                    f"[SMOKE OK] opponent={opp} link={link_name} chassis_perturb={ch_p} "
                    f"weak_ally={w_ally} steps={steps} perturbed_ticks="
                    f"{env.chassis_perturber.perturbed_ticks if env.chassis_perturber else 0}",
                    flush=True,
                )
            finally:
                env.close()


def build_markdown_report(summary_payload: dict, figures: dict[str, Path]) -> str:
    s_a = summary_payload["suites"]["suite_a_familiar_ai"]
    s_b = summary_payload["suites"]["suite_b_diverse_ood"]
    s_c = summary_payload["suites"]["suite_c_sim2real_stress"]
    sh = summary_payload["shadow_source"]

    lines = [
        "# RMUC 2027 决策层 Sim2Real 与反舒适区对抗评测报告",
        "",
        f"- **被测系统**：冻结基线 `8192＋修复` 稳定版（`StableController` + `ReadinessArena`，7m 地面禁对空一致约束）",
        f"- **2026 区域赛人类影子源**：`{sh['match_label']} 第{sh['round']}局`（**{sh['school']}** vs {sh['opponent_school']}，`game_id={sh['game_id']}`，覆盖 {sh['unique_slot_metre_cells']} 个机器人类别×米格）",
        f"- **总场次**：{summary_payload['total_games']} 场 420 秒完整原生对抗（全部红蓝同种子镜像配对）",
        "",
        "## 1. 三级压力套件总体对比（OOD 泛化落差）",
        "",
        "| 评测套件 | 场数 | 胜率 | 场均伤害 | 合并存活每分钟火力 | 场均阵亡 (总死) | 前哨敌控率 | 空间机动熵 (bits) | 己方半场驻留率 (`x<10m`) | 无敌情空等率 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, s in (
        ("Suite A · 内置熟对手 (Guard + Echo)", s_a),
        ("Suite B · 反舒适区 + 2026 真局人类影子", s_b),
        ("Suite C · Sim2Real 复合压力 (丢包延迟+底盘滞后+弱队友)", s_c),
    ):
        lines.append(
            f"| {label} | {s['n_games']} | {s['win_rate']*100:.1f}% ({s['wins']:.0f}/{s['n_games']}) | "
            f"{s['mean_damage']:.1f} | {s['pooled_damage_per_alive_min']:.1f} | "
            f"{s['mean_deaths']:.2f} ({s['total_deaths']}) | {s['mean_enemy_control_fraction']*100:.1f}% | "
            f"{s['mean_spatial_entropy_bits']:.2f} | {s['mean_own_half_camp_frac']*100:.1f}% | "
            f"{s['mean_idle_camping_frac']*100:.1f}% |"
        )

    lines.extend([
        "",
        "## 2. 分对手原型切片明细（照出具体战术短板）",
        "",
        "| 套件 | 对手原型 | 胜场 | 场均伤害 | 场均阵亡 | 前哨敌控率 | 最大推进 `maxX` | 空间熵 (bits) | 无敌情空等率 | 触发恢复中位距离 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for key, b in summary_payload["by_suite_and_opponent"].items():
        rec_dist = f"{b['recovery_trigger_median_dist_m']:.2f}m" if b["recovery_trigger_median_dist_m"] is not None else "—"
        lines.append(
            f"| `{b['suite']}` | `{b['opponent']}` | {b['wins']:.0f}/{b['n_games']} | {b['mean_damage']:.1f} | "
            f"{b['mean_deaths']:.2f} | {b['mean_enemy_control_fraction']*100:.1f}% | {b['max_pos_x_m']:.2f}m | "
            f"{b['mean_spatial_entropy_bits']:.2f} | {b['mean_idle_camping_frac']*100:.1f}% | {rec_dist} |"
        )

    lines.extend([
        "",
        "## 3. 局势条件站位审计（领先 vs 均势 vs 落后时模型会主动前压吗？）",
        "",
        "| 套件 | 领先时平均 `X` | 均势时平均 `X` | 落后时平均 `X` | 逆风前压增量 (`落后X - 领先X`) | 过中线拍数占比 (`X>14m`) |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for label, s in (
        ("Suite A · 内置熟对手", s_a),
        ("Suite B · 反舒适区 + 人类影子", s_b),
        ("Suite C · Sim2Real 复合压力", s_c),
    ):
        lx = s["situational_x_depth"]["leading"]["pos_x_mean"]
        ex = s["situational_x_depth"]["even"]["pos_x_mean"]
        tx = s["situational_x_depth"]["trailing"]["pos_x_mean"]
        lx_s = f"{lx:.2f}m" if lx is not None else "—"
        ex_s = f"{ex:.2f}m" if ex is not None else "—"
        tx_s = f"{tx:.2f}m" if tx is not None else "—"
        lines.append(
            f"| {label} | {lx_s} | {ex_s} | {tx_s} | "
            f"{s['situational_delta_trailing_minus_leading_m']:+.2f}m | {s['mean_midline_cross_frac']*100:.2f}% |"
        )

    lines.extend([
        "",
        "## 4. 诊断图表产物",
        "",
        f"- 轨迹与目标热力分布图：`{figures['trajectory_heatmaps']}`",
        f"- 六维能力雷达与局势站位对比图：`{figures['capability_radar']}`",
        "",
    ])
    return "\n".join(lines)


def prepare_environment(out_root: Path):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    base_config = json.loads(REFERENCE_PLAN.read_text(encoding="utf-8"))["config"]
    spec_runtime.setup(base_config)
    from rmuc_arena.engine import arena_map

    arena = arena_map("rmuc2027")
    shadow_path = out_root / "shadow_match_2026.json"
    shadow_meta = extract_shadow_trace(
        arena=arena,
        out_path=shadow_path,
        sqlite_path=DEFAULT_SQLITE,
        game_id=DEFAULT_GAME_ID,
    )
    strat_dir = out_root / "strategies"
    strat_paths = generate_strategies(
        baseline_path=Path(base_config["baseline"]),
        out_dir=strat_dir,
        shadow_json_path=shadow_path,
    )
    opponents = dict(base_config["opponents"])
    for k in ("turtle_lead_control", "wolfpack_anti_sentry", "split_feint_outpost", "shadow_human_2026"):
        opponents[k] = str(strat_paths[k])
    enriched = dict(base_config, opponents=opponents, output=str(out_root))
    return enriched, shadow_meta, strat_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    config, shadow_meta, strat_paths = prepare_environment(out_root)
    weak_ally_path = str(strat_paths["weak_passive_ally"])

    if args.smoke:
        run_smoke(config, weak_ally_path)
        return

    code_files = [
        Path(__file__).resolve(),
        *sorted((ROOT / "rm_rl/realism_eval7").glob("*.py")),
        *sorted(strat_paths.values()),
        out_root / "shadow_match_2026.json",
        Path(config["chase"]),
        Path(config["candidate_recovery"]),
    ]
    hashes = {str(p): digest(p) for p in code_files}
    signature = hashlib.sha256(
        json.dumps({"hashes": hashes, "jobs": SUITE_JOBS}, sort_keys=True).encode("utf-8")
    ).hexdigest()

    manifest_obj = {"signature": signature, "hashes": hashes, "jobs": SUITE_JOBS}
    write(out_root / "manifest.json", manifest_obj)
    for s_name in ("suite_a_familiar_ai", "suite_b_diverse_ood", "suite_c_sim2real_stress"):
        (out_root / s_name).mkdir(parents=True, exist_ok=True)
        write(out_root / s_name / "manifest.json", manifest_obj)
    t0 = time.monotonic()
    records = []

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context("spawn")) as pool:
        fut_map = {
            pool.submit(execute_one_job, config, spec, weak_ally_path, out_root, signature): idx
            for idx, spec in enumerate(SUITE_JOBS)
        }
        write(out_root / "progress.json", {"completed": 0, "total": len(SUITE_JOBS)})
        for fut in as_completed(fut_map):
            rec = fut.result()
            records.append(rec)
            write(out_root / "progress.json", {"completed": len(records), "total": len(SUITE_JOBS)})
            print(
                f"[{len(records):02d}/{len(SUITE_JOBS):02d}] {rec['suite']} | {rec['opponent']} ({rec['side']}) | "
                f"win={rec['diagnostics']['win']:.0f} dmg={rec['diagnostics']['damage_dealt']:.0f} "
                f"deaths={rec['diagnostics']['deaths']} enemy_ctrl={rec['diagnostics']['enemy_control_fraction']*100:.1f}% "
                f"H={rec['diagnostics']['spatial_entropy_bits']:.2f}b maxX={rec['diagnostics']['pos_x_max']:.1f}m "
                f"({rec['wall_s']:.1f}s)",
                flush=True,
            )

    # Sort deterministically matching SUITE_JOBS order
    order_key = {(j["suite"], j["opponent"], j["seed"], j["side"]): i for i, j in enumerate(SUITE_JOBS)}
    records.sort(key=lambda r: order_key[(r["suite"], r["opponent"], r["seed"], r["side"])])

    suites_summary = {}
    for s_name in ("suite_a_familiar_ai", "suite_b_diverse_ood", "suite_c_sim2real_stress"):
        sub = [r for r in records if r["suite"] == s_name]
        suites_summary[s_name] = summarize_suite(sub)

    by_opp = {}
    for r in records:
        key = f"{r['suite']}::{r['opponent']}"
        by_opp.setdefault(key, []).append(r)
    by_opp_summary = {}
    for key, sub in by_opp.items():
        agg = summarize_suite(sub)
        agg["suite"] = sub[0]["suite"]
        agg["opponent"] = sub[0]["opponent"]
        agg["max_pos_x_m"] = round(max(x["diagnostics"]["pos_x_max"] for x in sub), 3)
        by_opp_summary[key] = agg

    # Compute OOD & Sim2Real Generalization Gaps relative to Suite A
    s_a, s_b, s_c = suites_summary["suite_a_familiar_ai"], suites_summary["suite_b_diverse_ood"], suites_summary["suite_c_sim2real_stress"]
    generalization_gap = {
        "ood_opponent_vs_familiar": {
            "win_rate_delta": round(s_b["win_rate"] - s_a["win_rate"], 4),
            "mean_damage_delta": round(s_b["mean_damage"] - s_a["mean_damage"], 1),
            "pooled_dpm_delta": round(s_b["pooled_damage_per_alive_min"] - s_a["pooled_damage_per_alive_min"], 1),
            "mean_deaths_delta": round(s_b["mean_deaths"] - s_a["mean_deaths"], 2),
            "enemy_control_delta": round(s_b["mean_enemy_control_fraction"] - s_a["mean_enemy_control_fraction"], 4),
        },
        "sim2real_stress_vs_familiar": {
            "win_rate_delta": round(s_c["win_rate"] - s_a["win_rate"], 4),
            "mean_damage_delta": round(s_c["mean_damage"] - s_a["mean_damage"], 1),
            "pooled_dpm_delta": round(s_c["pooled_damage_per_alive_min"] - s_a["pooled_damage_per_alive_min"], 1),
            "mean_deaths_delta": round(s_c["mean_deaths"] - s_a["mean_deaths"], 2),
            "enemy_control_delta": round(s_c["mean_enemy_control_fraction"] - s_a["mean_enemy_control_fraction"], 4),
        },
    }

    summary_payload = {
        "schema": "realism_eval7_summary_v1",
        "total_games": len(records),
        "total_wall_s": round(time.monotonic() - t0, 2),
        "shadow_source": {k: v for k, v in shadow_meta.items() if k != "frames"},
        "suites": suites_summary,
        "by_suite_and_opponent": by_opp_summary,
        "generalization_gap": generalization_gap,
    }

    # Save full records (without heavy raw trajectory arrays in SUMMARY.json, keep trajectories in episodes.json)
    write(out_root / "episodes.json", records)
    write(out_root / "SUMMARY.json", summary_payload)
    figures = render_diagnostic_figures(summary_payload, records, out_root / "figures")
    report_md = build_markdown_report(summary_payload, figures)
    (out_root / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"\nCompleted {len(records)} full 420s games in {summary_payload['total_wall_s']:.1f}s -> {out_root / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
