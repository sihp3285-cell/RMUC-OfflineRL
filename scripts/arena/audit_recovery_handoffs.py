"""Read archived full-match decisions without loading a controller or the simulator."""

import argparse
from collections import Counter
import gzip
import hashlib
from itertools import groupby
import json
from math import dist, isclose
from pathlib import Path


def source(row):
    return row["decision"]["supervision"]["action_source"]


def summarize(rows):
    first, last = rows[0], rows[-1]
    executed = Counter(tuple(r["goal"]) for r in rows if r["goal"] is not None)
    return {
        "decision_start_s": first["decision"]["time"],
        "decision_last_s": last["decision"]["time"],
        "sample_start_s": first["time"],
        "sample_end_s": last["time"],
        "samples": len(rows),
        "max_displacement_from_first_sample_m": max(
            dist(first["position"], r["position"]) for r in rows
        ),
        "distinct_raw_goals": len({tuple(r["raw_goal"]) for r in rows if r["raw_goal"] is not None}),
        "distinct_effective_goals": len(executed),
        "most_common_effective_goal": executed.most_common(1),
        "missing_effective_goals": sum(r["goal"] is None for r in rows),
        "boundary_reasons": dict(Counter((r["boundary"] or {}).get("reason", "unrecorded") for r in rows)),
        "hp_gains_between_samples": sum(b["hp"] > a["hp"] for a, b in zip(rows, rows[1:])),
    }


def audit_game(trace):
    result = json.loads((trace.parent / "result.json").read_text())
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    if not result["is_complete_game"] or digest != result["trace_sha256"]:
        raise ValueError(f"Incomplete game or trace checksum mismatch in {trace}")
    with gzip.open(trace, "rt") as stream:
        rows = [json.loads(line) for line in stream]
    for i, row in enumerate(rows):
        start = row["decision"]["time"]
        if start >= row["time"] or (i and not isclose(start, rows[i - 1]["time"], abs_tol=1e-6)):
            raise ValueError(f"Broken decision/sample timeline in {trace} at row {i + 1}")

    # Use the task recorded at decision time. A death can occur before the
    # corresponding position sample, so keep that sample in a separate group.
    def recovery_key(row):
        task = row["decision"]["task"] or {}
        if task.get("kind") == "recovery" and row["decision"]["mode"] == "recovery":
            return source(row), task["phase"], task["failure"], row["alive"]
        return None

    recovery = []
    for key, group in groupby(rows, key=recovery_key):
        if key is not None:
            owner, phase, failure, alive = key
            recovery.append(dict(source=owner, phase=phase, failure=failure,
                                 alive_at_sample=alive, **summarize(list(group))))
    by_time = {r["decision"]["time"]: i for i, r in enumerate(rows)}
    transitions = []
    for event in result.get("events", []):
        if event["kind"].startswith("cross_"):
            i = by_time[event["time"]]
            transitions.append({
                "decision_s": event["time"], "event": event["kind"], "reason": event.get("reason"),
                "previous_source": source(rows[i - 1]) if i else None, "source": source(rows[i]),
            })
    return dict(game=result["job"], policy=result["policy"], trace_sha256=digest,
                decisions=len(rows), transitions=transitions, recovery_segments=recovery)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path, help="Existing trace.jsonl.gz files")
    parser.add_argument("--check-failed-owner", action="store_true",
                        help="Exit 1 if the recovery network retains a failed live task across decisions")
    args = parser.parse_args()
    reports = [audit_game(path) for path in args.traces]
    print(json.dumps(reports, indent=2, ensure_ascii=False))
    if args.check_failed_owner:
        repeated = any(
            s["phase"] == "failed" and s["source"] == "recovery_network"
            and s["alive_at_sample"] and s["samples"] >= 2
            for report in reports for s in report["recovery_segments"]
        )
        raise SystemExit(int(repeated))


if __name__ == "__main__":
    main()
