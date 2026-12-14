"""Paired, unarmed station ablation with the frozen November runner and new layouts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil

from scripts.arena.train_recovery_width import CONFIG, digest, episode, protocol, write_json

ROOT = Path(__file__).resolve().parents[2]
WIDTH = ROOT / "rm_runs/radar_recovery_width_20261123"
GROUPS = {"adjacent": 261212100, "regular": 261212200}
ARMS = ("baseline", "direct", "tuned128", "tuned256")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    config = json.loads(CONFIG.read_text())
    original = json.loads((WIDTH / "protocol.json").read_text())
    if protocol(config) != original:
        raise ValueError("Width experiment configuration, runner or source checkpoint changed")
    hashes = {}
    metrics = json.loads((WIDTH / "training.json").read_text())
    for arm in ("tuned128", "tuned256"):
        hashes[arm] = digest(WIDTH / f"{arm}.pt")
        if hashes[arm] != metrics[arm]["sha256"]:
            raise ValueError(f"{arm} checkpoint changed")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "eval").mkdir()
    for arm in hashes:
        shutil.copyfile(WIDTH / f"{arm}.pt", out / f"{arm}.pt")
    jobs = [(config, out, "eval", group, first + i, side, arm)
            for i in range(8) for group, first in GROUPS.items()
            for side in original["sides"] for arm in ARMS]
    write_json(out / "plan.json", dict(groups=GROUPS, layouts_per_group=8, arms=ARMS,
                                      original=original, checkpoint_sha256=hashes,
                                      baseline_driver_sha256=digest(config["baseline"])))
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(episode, jobs):
            results.append(row)
            if len(results) % len(ARMS) == 0:
                matched = results[-len(ARMS):]
                for key in ("group", "seed", "side", "spawn", "heading", "start_s", "first_observation_sha256"):
                    if any(r[key] != matched[0][key] for r in matched):
                        raise ValueError(f"Unmatched {key} at {row['seed']}")
                print(len(results), len(jobs), row["group"], row["side"],
                      [int(r["passed"]) for r in matched], flush=True)
    write_json(out / "eval_results.json", results)


if __name__ == "__main__":
    main()
