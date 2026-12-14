"""Paired unarmed station checks. Reuse development layouts, never train."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
import json
from pathlib import Path
from unittest.mock import patch

from scripts.arena import validate_recovery_motion as motion
from scripts.arena import train_recovery_width as station
from scripts.arena.audit_recovery_architecture import ROOT, GROUPS, WIDTH

RUNS = ROOT / "rm_runs"
SOURCE = RUNS / "architecture_audit_20261212_four_arm"
PPO = RUNS / "radar27_goal_contract7_near_ppo_resume3"
BC = RUNS / "radar27_goal_contract7_aggressive_v2/recovery/stages/near/bc/best.pt"
ARMS = ("direct", "bc", "baseline", "tuned256")


def read(path):
    return json.loads(path.read_text())


def run(job):
    output, group, seed, side, arm, fallback = job
    config = read(station.CONFIG)
    if arm == "bc":
        config["candidate_recovery"] = str(BC)
    # Change only the extra navigation fallback in the unarmed single-vehicle harness.
    context = nullcontext() if fallback else patch.object(motion, "install_executor", lambda env: None)
    with context:
        row = station.episode((config, output, "fallback" if fallback else "stock",
                               group, seed, side, arm))
    return dict(row, variant=arm, fallback=fallback)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    out = args.output.resolve()
    config = read(station.CONFIG)
    plan = read(SOURCE / "plan.json")
    if (station.protocol(config) != plan["original"] or plan["groups"] != GROUPS
            or station.digest(config["baseline"]) != plan["baseline_driver_sha256"]):
        raise ValueError("Station reference changed")
    bc_hash = read(PPO / "manifest.json")["hashes"][str(BC)]
    if station.digest(BC) != bc_hash or station.digest(WIDTH / "tuned256.pt") != plan["checkpoint_sha256"]["tuned256"]:
        raise ValueError("Changed weights")
    out.mkdir(parents=True, exist_ok=False)
    (out / "stock").mkdir()
    (out / "fallback").mkdir()
    (out / "tuned256.pt").symlink_to(WIDTH / "tuned256.pt")
    previous = [dict(r, fallback=True) for r in read(SOURCE / "eval_results.json") if r["variant"] in ARMS]
    for row in previous:
        filename = "{group}-{seed}-{side}-{variant}.json".format(**row)
        if dict(read(SOURCE / "eval" / filename)["result"], fallback=True) != row:
            raise ValueError("Prior receipt mismatch")
    jobs = [(out, group, first + i, side, arm, fallback)
            for i in range(8) for group, first in GROUPS.items() for side in ("red", "blue")
            for arm in ARMS for fallback in (True, False) if not fallback or arm == "bc"]
    station.write_json(out / "plan.json", dict(reference=plan, bc_sha256=bc_hash, arms=ARMS,
                       source=str(SOURCE), reused=len(previous), new=len(jobs),
                       script_sha256=station.digest(__file__), motion_sha256=station.digest(motion.__file__),
                       design="Same 16 development layouts. Only the extra navigation fallback is toggled."))
    rows = previous.copy()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, row in enumerate(pool.map(run, jobs), 1):
            rows.append(row)
            if i % 20 == 0:
                print(i, "/", len(jobs), flush=True)
    index = {(r["group"], r["seed"], r["side"], r["variant"], r["fallback"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != 256:
        raise ValueError("Unexpected coverage")
    for _, group, seed, side, arm, fallback in jobs:
        before = index[group, seed, side, "baseline", True]
        current = index[group, seed, side, arm, fallback]
        for key in ("spawn", "heading", "start_s", "first_observation_sha256"):
            if before[key] != current[key]:
                raise ValueError((key, seed, side, arm, fallback))
    station.write_json(out / "results.json", rows)


if __name__ == "__main__":
    main()
