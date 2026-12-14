"""Read-only verification of the first run and the independent online expansion."""
import argparse
from pathlib import Path

import numpy as np

from . import confirm, report, selector
from .cases import ARMS, ROOT, read, sha


def verify(root, out):
    plan, expansion = read(root / "plan.json"), read(out / "plan.json")
    if (expansion["runner"] != sha(Path(confirm.__file__))
            or expansion["protocol"] != sha(ROOT / "docs/STATION_CONFIRM_PLAN_20261212.md")
            or expansion["frozen"] != read(root / "selection.json")
            or any(sha(k) != v for k, v in plan["inputs"].items())):
        raise ValueError("Changed input")
    if report.report(root) != read(root / "summary.json"):
        raise ValueError("First-round summary mismatch")
    rows = read(out / "results.json")
    if confirm.summarize(rows, expansion["cases"]) != read(out / "summary.json"):
        raise ValueError("Expansion summary mismatch")
    seeds = {c["seed"] for c in expansion["cases"]}
    if (len(seeds) != 36 or seeds & {c["seed"] for c in plan["cases"]} or len(rows) != 216):
        raise ValueError("Unexpected test coverage")
    trajectories = {}
    decisions = 0
    for row in rows:
        path = out / "traces" / f"{row['key']}-{row['arm']}.json"
        entry = read(path)
        trace = entry.pop("trace")
        if dict(entry, sha256=sha(path)) != row or row["passed"] != (row["dwell_s"] >= 3):
            raise ValueError(path)
        for a, b in zip(trace, trace[1:]):
            if (a["published"] is not None) != b["history_valid"]:
                raise ValueError("Uncommitted history")
        decisions += len(trace)
        trajectories[row["key"], row["arm"]] = trace
    matches = 0
    for row in rows:
        if row["arm"] != "selector":
            continue
        x = np.asarray([row["startup"]["features"]], np.float32)
        pred = selector.predict(root, expansion["frozen"], x)
        arm = ARMS[selector.choices(pred)[0]]
        if (arm != row["choice"]["arm"] or row["choice"]["features"] != row["startup"]["features"]
                or not np.allclose(row["choice"]["scores"], pred[0], rtol=1e-6)):
            raise ValueError("Incorrect decision")
        if arm in ("direct", "ppo8192"):
            if trajectories[row["key"], arm] != trajectories[row["key"], "selector"]:
                raise ValueError("Selected trajectory differs from fixed replay")
            matches += 1
    return dict(episodes=len(rows), decisions=decisions, identical_fixed_replays=matches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(verify(args.root, args.out))
