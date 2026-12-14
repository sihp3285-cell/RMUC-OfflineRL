"""Isolated stop/ack bench. No simulator or robot connection."""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "rm_runs"


class BenchExecutor:
    def __init__(self):
        self.goal = (1, 1)
        self.cancel_count = 0

    def cancel(self):
        self.cancel_count += 1
        self.goal = None
        return self.goal is None


class RecoveryStop:
    def __init__(self):
        self.blocked = False

    def tick(self, demand, failed, executor):
        if not demand:
            self.blocked = False
            return False
        if failed and not self.blocked:
            if not executor.cancel():
                raise RuntimeError("Executor did not acknowledge cancellation")
            self.blocked = True
        return not self.blocked


def check(trace):
    result = json.loads((trace.parent / "result.json").read_text())
    assert result["is_complete_game"] and hashlib.sha256(trace.read_bytes()).hexdigest() == result["trace_sha256"]
    latch, executor = RecoveryStop(), BenchExecutor()
    failed_samples = observed = recovery = retained = 0
    with gzip.open(trace, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            d = row["decision"]
            if d["mode"] != "recovery":
                latch.tick(False, False, executor)
                continue
            recovery += 1
            task = d.get("task") or {}
            owner = (d.get("supervision") or {}).get("action_source")
            if owner is None or "phase" not in task:
                continue
            observed += 1
            failed = task["phase"] == "failed"
            active = latch.tick(True, failed, executor)
            if failed and owner == "recovery_network" and row["alive"]:
                failed_samples += 1
                retained += int(active)
    return dict(game=result["job"], recovery=recovery, observable=observed,
                recorded_failed_samples=failed_samples, bench_retained=retained,
                bench_cancel_ack=executor.cancel_count)


if __name__ == "__main__":
    latch, executor = RecoveryStop(), BenchExecutor()
    assert latch.tick(True, False, executor) and executor.goal is not None
    for _ in range(3):
        assert not latch.tick(True, True, executor) and executor.goal is None
    assert executor.cancel_count == 1 and not latch.tick(True, False, executor)
    assert not latch.tick(False, False, executor) and latch.tick(True, False, executor)
    groups = {}
    for run, policy in [("engineering_fresh_v1", "conditional"), ("engineering_fresh_v1", "new_recovery"),
                        ("engineering_fresh_v1", "resources_return"), ("battle_full_v2", "cross_rule"),
                        ("staged_full_v3", "cross")]:
        directory = RUNS / ("radar27_adaptive_cross7_" + run) / "games" / policy
        cases = [check(p) for p in sorted(directory.glob("*/trace.jsonl.gz"))]
        assert len(cases) == 6
        groups[policy] = cases
        print(policy, *[sum(c[k] for c in cases) for k in
              ("recovery", "observable", "recorded_failed_samples", "bench_retained", "bench_cancel_ack")])
    (RUNS / "recovery_stop_bench/results.json").write_text(json.dumps(groups, indent=2))
