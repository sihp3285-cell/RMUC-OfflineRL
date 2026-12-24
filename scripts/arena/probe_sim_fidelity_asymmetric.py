"""Arena 2027 Simulator Fidelity Stress Probe: Realistic Asymmetric Weapon Ranges.

Audits how `baseline_8192_stable` vs `D_full_7p_v4` behave when the simulator removes
the artificial symmetric 7.0m cap on non-sentry robots:
  - Both Sentries (slot 7): strictly capped at 7.0m (real hardware ground truth!)
  - Infantry (slots 3, 4): 10.0m realistic effective range
  - Hero 42mm (slot 1): 14.0m realistic effective range
  - Aerial (slot 6): native behavior (unmodified)

Never modifies any frozen baseline or `rm_rl/specialist7/` source file.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path
import time
from unittest.mock import patch

import torch

from rm_rl.continuous.env import Executor, sentry
from rm_rl.continuous_tasks import env as arena_env
from rm_rl.continuous_tasks.common import ROOT, digest, patch_search, write
from rm_rl.decision_arch7.controller import DecisionArchController
from rm_rl.goal_contract7.navigation import Planner
from rm_rl.league_v2.pool import load_pool_v2, register_pool_v2_in_config
from rm_rl.radar_link_sim.profiles import scenario
from rm_rl.radar_link_sim.transport import LinkAdapter
from rm_rl.radar_stability.policy import StableController
from rm_rl.realism_eval7.diagnostics import analyze_match_trace
from rm_rl.recovery_supervisor7 import run as native
from rm_rl.specialist7 import runtime
from rm_rl.specialist7.weapons import certify as certify_7m, gap, install as install_7m
from rm_rl.waypoint.research_run import CheckedRunner
from scripts.arena.eval_league_v2_matrix import analyze_forward_spatial_trace, render_report
from scripts.arena.run_realism_eval7 import Sim2RealArena
from scripts.arena.validate_radar_resilience import trace_path


ROLE_RANGE_M = {
    1: 14.0,  # Hero 42mm
    3: 10.0,  # Infantry
    4: 10.0,  # Infantry
    7: 7.0,   # Sentry (real hardware 7.0m!)
}


def install_asymmetric_weapon_gate(module, role_ranges: dict[int, float] = ROLE_RANGE_M):
    """Per-role ground weapon gate: Sentry=7m, Infantry=10m, Hero=14m."""
    if hasattr(module, "_asym_weapon_audit"):
        return module._asym_weapon_audit
    audit = Counter()
    original_weapon = module.weapon

    def weapon(robot, ctx, *args, **kwargs):
        if robot.get("role") == "aerial":
            return original_weapon(robot, ctx, *args, **kwargs)
        slot = int(robot.get("slot", 7))
        max_r = float(role_ranges.get(slot, 7.0))
        safe = copy.copy(ctx)
        safe.obs = dict(ctx.obs)
        enemies = [
            e
            for e in ctx.obs["enemies"]
            if e.get("role") != "aerial" and e.get("slot") not in (6, "6") and gap(robot, e) <= max_r
        ]
        safe.obs["enemies"] = enemies
        safe.obs["enemy_drones"] = []
        if hasattr(safe, "_structure_target"):
            delattr(safe, "_structure_target")
        hostile = ctx.hostile_outpost
        vulnerable = ctx.enemy_base_vulnerable
        base_pos = ctx.obs["bases"][ctx.enemy]

        def outpost():
            res = hostile()
            if res is None or gap(robot, res) > max_r:
                return None
            return res

        def base():
            return gap(robot, base_pos) <= max_r and vulnerable()

        safe.hostile_outpost = outpost
        safe.enemy_base_vulnerable = base
        kwargs["drones_too"] = False
        if args:
            args = (min(float(args[0]), max_r), *args[1:])
        else:
            kwargs["reach"] = min(float(kwargs.get("reach", max_r)), max_r)
        res = original_weapon(robot, safe, *args, **kwargs)
        if res.get("fire"):
            audit[f"fire_slot_{slot}"] += 1
        return res

    module.weapon = weapon
    module._asym_weapon_audit = audit
    module._specialist7_weapon_audit = dict(counts=audit, recent={})
    return audit


class AsymmetricRangeArena(Sim2RealArena):
    """Our Sentry stays strictly certified at 7.0m; other ground robots use realistic role ranges."""

    def fresh_strategies(self):
        runtime.reset_caches()
        sdk = str(Path(self.c["app"]) / "rmuc_arena")
        self.executors = {side: Executor(self.c["baseline"], sdk, side) for side in ("red", "blue")}
        for side, executor in self.executors.items():
            patch_search(executor.module, self.c["local_search_rad_s"])
            original = executor.module.drive

            def drive(robot, goal, obs, memory, tolerance=0.35, _original=original, _side=side):
                if robot["team"] == _side and int(robot["slot"]) == 7:
                    tolerance = min(tolerance, 0.08)
                return _original(robot, goal, obs, memory, tolerance)

            executor.module.drive = drive
            install_7m(executor.module)  # Our Sentry strictly certified at 7.0m!

        paths = sorted(set([self.c["baseline"], *self.c["opponents"].values()]))
        ally_p = getattr(self, "ally_path", None) or getattr(self, "_ally_path", None)
        if ally_p:
            paths = sorted(set([*paths, ally_p]))
        self.runners = {p: CheckedRunner(p, sdk) for p in paths}
        for runner in self.runners.values():
            install_asymmetric_weapon_gate(runner.module, ROLE_RANGE_M)

    def _commands(self):
        result = self.raw_commands()
        own = result[self.side]
        # Strictly certify our Sentry (slot 7) at <= 7.0m!
        certify_7m(self.executor.module, self.frame, {"7": own["7"]}, self.side)
        r = sentry(self.frame, self.side)
        dt = 0.1
        cmd = own["7"]
        self.native_stats["weak_alive_s"] += dt * bool(r["alive"] and r["weak"])
        self.native_stats["weak_armed_s"] += dt * bool(r["alive"] and r["weak"] and r["ammo"] > 0)
        self.native_stats["empty_ammo_alive_s"] += dt * bool(r["alive"] and r["ammo"] == 0)
        self.native_stats["fire_requests"] += bool(cmd.get("fire"))
        if cmd.get("fire") and r["weak"]:
            raise AssertionError("Weak sentry requested fire")
        state = (r["alive"], r["weak"])
        if state != self.last_native_state:
            self.native_events.append(
                dict(time=self.frame["time"], alive=r["alive"], weak=r["weak"], hp=r["hp"], ammo=r["ammo"], damage=r["damage"])
            )
            self.last_native_state = state
        if self.keep_native_trace:
            self.native_trace.append(
                dict(
                    time=self.frame["time"],
                    alive=r["alive"],
                    weak=r["weak"],
                    hp=r["hp"],
                    ammo=r["ammo"],
                    heat=r["heat"],
                    damage=r["damage"],
                    fire=bool(cmd.get("fire")),
                    can_fire=bool(self.executor.module.can_fire(r)),
                    selection=self.executor.module._specialist7_weapon_audit["recent"].get(r["id"]),
                    own_base_hp=self.frame["bases"][self.side]["hp"],
                    enemy_base_hp=self.frame["bases"][self.other]["hp"],
                    own_control=self.frame["teams"][self.side]["control"],
                    enemy_control=self.frame["teams"][self.other]["control"],
                )
            )
        return result


def _run_probe_game(args: tuple) -> dict:
    base_cfg, sys_name, spec, ally_path, out_root, signature = args
    torch.set_num_threads(1)
    local_out = out_root / sys_name / spec["suite"] / f"{spec['opponent']}__with__{spec['teammate']}"
    local_cfg = dict(base_cfg, output=str(local_out))
    job = {"opponent": spec["opponent"], "seed": spec["seed"], "side": spec["side"]}

    def make_adapter(sensor_cfg, side, seed):
        return LinkAdapter(sensor_cfg, side, seed, links=scenario(spec["link"]))

    def make_controller(cfg, return_enabled, route_enabled):
        if sys_name == "baseline_8192_stable":
            return StableController(cfg, return_enabled=return_enabled, route_enabled=route_enabled)
        return DecisionArchController(cfg, group=sys_name)

    def make_env(cfg):
        return AsymmetricRangeArena(cfg, chassis_perturb=False, ally_path=ally_path)

    def attach(env, cfg):
        env.planner = Planner(env.guard, env.side, cfg["lineup"]["7"])
        env.execution_counts = Counter()

    job_sig = hashlib.sha256(
        json.dumps({"sig": signature, "sys": sys_name, "spec": spec}, sort_keys=True).encode("utf-8")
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
        "benchmark": "asymmetric_range_probe",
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
    parser.add_argument("--systems", nargs="+", default=["baseline_8192_stable", "D_full_7p_v4"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    out_root = args.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()

    base_cfg_raw = json.loads((ROOT / "configs/radar/adaptive_cross7_engineering_fresh_v1.json").read_text(encoding="utf-8"))
    pool = load_pool_v2()
    base_cfg, _, ally_paths = register_pool_v2_in_config(base_cfg_raw, pool)

    # 6 diverse probe opponents (base_strong + pressure + anti-pocket) × red/blue = 12 matches/system
    probe_opps = [
        ("base_strong", "gemini38_2027_hunter"),
        ("base_strong", "opus_guard"),
        ("base_strong", "opus_assault"),
        ("base_strong", "trident"),
        ("expanded_builtin", "gpt61_2027_pressure"),
        ("anti_pocket_exploiter", "pocket_punisher_focus"),
    ]
    specs = []
    for i, (tier, opp) in enumerate(probe_opps):
        for j, side in enumerate(("red", "blue")):
            specs.append(
                {
                    "suite": f"asym_{tier}",
                    "opponent": opp,
                    "teammate": "strategy3_baseline",
                    "link": "reference",
                    "seed": 25171000 + i * 100 + j,
                    "side": side,
                }
            )
    write(out_root / "probe_specs.json", specs)

    code_paths = [Path(__file__).resolve()]
    hashes = {str(p): digest(p) for p in code_paths}
    sig = hashlib.sha256(json.dumps({"hashes": hashes, "systems": args.systems}, sort_keys=True).encode("utf-8")).hexdigest()
    write(out_root / "manifest.json", {"signature": sig, "hashes": hashes, "systems": args.systems, "role_ranges_m": ROLE_RANGE_M})

    tasks = []
    for sys_name in args.systems:
        for spec in specs:
            local_out = out_root / sys_name / spec["suite"] / f"{spec['opponent']}__with__{spec['teammate']}"
            local_out.mkdir(parents=True, exist_ok=True)
            write(local_out / "manifest.json", {"signature": sig, "hashes": hashes, "systems": args.systems})
            tasks.append((base_cfg, sys_name, spec, ally_paths[spec["teammate"]], out_root, sig))

    print(f"[ASYM-RANGE-PROBE] Launching {len(tasks)} matches (Sentry=7m, Infantry=10m, Hero=14m) on {args.workers} workers...", flush=True)
    results = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
        futs = [ex.submit(_run_probe_game, t) for t in tasks]
        for fut in as_completed(futs):
            rec = fut.result()
            results.append(rec)
            m, sp = rec["metrics"], rec["spatial"]
            print(
                f"[{len(results):02d}/{len(tasks)}] {rec['system']:20s} {rec['opponent']:24s} ({rec['side']:4s}): "
                f"win={int(m['win'])} dmg={m['damage_dealt']:5.0f} d={m['deaths']}({sp['deaths_in_pocket']}p) "
                f"hp_taken={sp['hp_taken']:.0f} pk={sp['pocket_pct']:4.1f}% eh={sp['enemy_half_pct']:4.1f}%",
                flush=True,
            )

    results.sort(key=lambda r: (args.systems.index(r["system"]), r["opponent"], r["side"]))
    write(out_root / "episodes.json", results)
    wall = time.monotonic() - t0
    report_md = render_report(results, args.systems, wall)
    (out_root / "REPORT.md").write_text(report_md, encoding="utf-8")
    print(f"\n[ASYM-RANGE-PROBE] Done in {wall:.1f}s -> {out_root / 'REPORT.md'}\n", flush=True)
    print(report_md, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
