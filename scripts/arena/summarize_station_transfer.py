"""Audit near-course coverage and action labels against logged station requests."""
import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from rm_rl.continuous_recovery.env import distance
from scripts.arena.audit_station_transfer import (
    ARMS, BC, GROUPS, PPO, RUNS, SOURCE, motion, read, station,
)


def bands(values):
    d = np.asarray(values)
    return dict(n=len(d), median_m=float(np.median(d)) if len(d) else None,
                max_m=float(d.max()) if len(d) else None,
                below4=int((d < 4).sum()), mid4to9=int(((d >= 4) & (d < 9)).sum()),
                far9plus=int((d >= 9).sum()))


def training(zone):
    selected = read(BC.parent.parent / "demonstrations/selected.json")
    labels, errors, initial = [], [], []
    for row in selected:
        if station.digest(row["data_file"]) != row["data_sha256"]:
            raise ValueError("Changed demonstration")
        with np.load(row["data_file"]) as data:
            keep = data["weight"] > 0
            x, y = data["obs"][keep], data["goal"][keep]
            labels.extend(y)
            errors.extend(np.linalg.norm(x[:, 343:345] * [28., 15.] - y, axis=1))
            initial.append(distance(x[0, [30, 33]] * [28., 15.], zone))
    path = PPO / "recovery"
    events = [e for e in map(json.loads, (path / "events.jsonl").read_text().splitlines())
              if e["status"] == "ppo_training"]
    episodes = list(map(json.loads, (path / "ppo/episodes.jsonl").read_text().splitlines()))
    if sum(e["episodes"] for e in events) != len(episodes):
        raise ValueError("Incomplete episode log")
    n = sum(e["episodes"] for e in events if e["steps"] <= 8192)
    dev = read(path / "ppo/checks/8192/results.json")
    return dict(bc_first_received=bands(initial), labels=len(labels),
                distinct_xy=len(np.unique(labels, axis=0)), copy_max_error_m=float(max(errors)),
                ppo_completed_since_resume_through_8192=bands([r["initial_course_distance_m"] for r in episodes[:n]]),
                development=bands([r["metrics"]["initial_course_distance_m"] for r in dev]))


def coverage(zone, traces):
    entries, steps, games_with_calls = [], [], 0
    for path, sha in traces:
        if station.digest(path) != sha:
            raise ValueError(f"Trace changed: {path}")
        last, previous, calls = None, None, 0
        with gzip.open(path) as lines:
            for row in map(json.loads, lines):
                decision = row["decision"]
                source = decision["supervision"]["action_source"]
                if source == "recovery_network":
                    if previous is None or abs(previous["time"] - decision["time"]) > 1e-5:
                        raise ValueError("No aligned telemetry")
                    xy = [previous["received_fields"][f"ally.7.{axis}"]["value"] for axis in ("x", "y")]
                    d = distance(xy, zone)
                    steps.append(d)
                    if last != source:
                        entries.append(dict(game=str(path.relative_to(RUNS)), t=decision["time"],
                                            distance_m=d, previous=last, first_for_game=calls == 0,
                                            task_elapsed_s=decision["task"]["elapsed"]))
                    calls += 1
                last, previous = source, row
        games_with_calls += int(calls > 0)
    return dict(games=len(traces), games_with_calls=games_with_calls,
                first_call_per_game=bands([e["distance_m"] for e in entries if e["first_for_game"]]),
                repeated_entries=bands([e["distance_m"] for e in entries if not e["first_for_game"]]),
                all_entries=bands([e["distance_m"] for e in entries]), all_steps=bands(steps), entries=entries)


def transfer(out):
    rows = read(out / "results.json")
    reference = read(out / "plan.json")
    if reference["script_sha256"] != station.digest(Path(__file__).with_name("audit_station_transfer.py")):
        raise ValueError("Changed experiment runner")
    index = {}
    for r in rows:
        folder = out / "stock"
        if r["fallback"]:
            folder = out / "fallback" if r["variant"] == "bc" else SOURCE / "eval"
        receipt = read(folder / "{group}-{seed}-{side}-{variant}.json".format(**r))
        if (dict(receipt["result"], fallback=r["fallback"]) != r or len(receipt["trace"]) != 36
                or r["passed"] != (r["dwell_s"] >= 3)):
            raise ValueError("Mismatched episode")
        key = (r["seed"], r["side"], r["variant"], r["fallback"])
        index[key] = r
    if len(rows) != 256 or len(index) != 256:
        raise ValueError("Incomplete pairs")
    results = {}
    for group, first in GROUPS.items():
        output = {}
        for arm in ARMS:
            pairs = []
            for seed in range(first, first + 8):
                for side in ("red", "blue"):
                    ref = index[seed, side, "baseline", True]
                    pair = [index[seed, side, arm, enabled] for enabled in (False, True)]
                    for r in pair:
                        if r["group"] != group or any(ref[k] != r[k] for k in (
                                "spawn", "heading", "start_s", "first_observation_sha256")):
                            raise ValueError("Unmatched startup")
                    pairs.append([int(r["passed"]) for r in pair])
            a = np.asarray(pairs)
            output[arm] = dict(stock=int(a[:, 0].sum()), fallback=int(a[:, 1].sum()),
                               gain=int((a[:, 1] > a[:, 0]).sum()), loss=int((a[:, 1] < a[:, 0]).sum()),
                               mirror_disagreements=(a[::2] != a[1::2]).sum(0).tolist(), pairs=pairs)
        results[group] = output
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    motion.setup(read(station.CONFIG))
    from rmuc_arena.engine import arena_map
    zone = next(z for z in arena_map("rmuc2027")["zones"] if z["id"] == "red_supply")
    pairs = read(RUNS / "radar_stability_20261124/validated.json")["pairs"]
    traces = [(Path(p["stable"]["trace"]), p["stable"]["trace_sha256"]) for p in pairs]
    report = dict(training=training(zone), stability=coverage(zone, traces))
    for run in ("radar27_recovery_supervisor7_v1", "radar27_recovery_fullprobe7_v1"):
        games = sorted((RUNS / run / "games/resources_return").glob("*/result.json"))
        report[run] = coverage(zone, [(p.with_name("trace.jsonl.gz"), read(p)["trace_sha256"]) for p in games])
    report["transfer"] = transfer(args.folder)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
