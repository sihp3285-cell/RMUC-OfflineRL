"""Independent unarmed check with the frozen selector acting on the first observation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import random
from unittest.mock import patch

import numpy as np

from . import collect, selector
from .cases import ARMS, BANDS, HORIZON, ROOT, distance, manifest, read, sha, write

BASE = collect.Proposal
METHODS = ("direct", "ppo8192", "selector")


class Online(BASE):
    folder = None

    def predict(self, obs, task, zone):
        if self.driver == "selector":
            p = collect.localization(obs)
            features = collect.public_features(p, task.goal, task.planner, zone, bool(obs[320]))
            frozen = read(self.folder / "selection.json")
            scores = selector.predict(self.folder, frozen, np.asarray([features], np.float32))
            self.arm = ARMS[selector.choices(scores)[0]]
            self.driver = "route" if self.arm == "hybrid" else self.arm
            self.record.append(dict(arm=self.arm, features=features, scores=scores[0].tolist()))
        return super().predict(obs, task, zone)


def fresh_cases():
    _, guard, zone = collect.setup()
    planner = collect.motion.Planner(guard)
    for j, (group, (lo, hi)) in enumerate(BANDS.items()):
        for i in range(12):
            seed = 261219000 + 100*j + i
            rng = random.Random(seed)
            for _ in range(5000):
                xy = [rng.uniform(.65, 13.6), rng.uniform(.65, 14.35)]
                if lo <= distance(xy, zone) < hi and guard.valid(xy) and planner.safe.valid(xy):
                    break
            else:
                raise ValueError(seed)
            heading = rng.uniform(-math.pi, math.pi)
            for side in ("red", "blue"):
                yield dict(key=f"{seed}-{side}", seed=seed, group=group, side=side, xy=xy,
                           heading=heading, last_raw=None, last_goal=None)


def one(job):
    root, out, case, arm = job
    path = out / "traces" / f"{case['key']}-{arm}.json"
    Online.folder, Online.record = root, []
    with patch.object(collect, "Proposal", Online):
        r = collect.episode(case, arm)
    if arm == "selector":
        if len(Online.record) != 1 or Online.record[0]["features"] != r["startup"]["features"]:
            raise ValueError("Invalid online selection")
        r["choice"] = Online.record[0]
    write(path, r)
    del r["trace"]
    return dict(r, sha256=sha(path))


def summarize(rows, cases):
    index = {(r["key"], r["arm"]): r for r in rows}
    if len(index) != len(rows) or len(rows) != len(cases)*3:
        raise ValueError("Incomplete pairs")
    groups = {"all": [], **{k: [] for k in BANDS}}
    for c in cases:
        batch = {a: index[c["key"], a] for a in METHODS}
        start = batch["direct"]["startup"]
        if any(r["startup"] != start for r in batch.values()):
            raise ValueError("Different startup")
        batch["distance"] = batch["ppo8192" if start["band"] == "far" else "direct"]
        for group in ("all", c["group"]):
            groups[group].append((c["seed"], batch))
    report = {}
    for g, records in groups.items():
        scores = {}
        for arm in (*METHODS, "distance"):
            samples = [b[arm] for _, b in records]
            scores[arm] = dict(passed=sum(s["passed"] for s in samples), n=len(samples),
                               mean_capped_s=sum(s["completion_s"] or HORIZON for s in samples)/len(samples))
        delta = {}
        for seed, b in records:
            diff = int(b["selector"]["passed"]) - int(b["distance"]["passed"])
            delta[seed] = delta.get(seed, 0) + diff
        gain = sum(d > 0 for d in delta.values())
        loss = sum(d < 0 for d in delta.values())
        n = gain + loss
        prob = min(1., 2 * sum(math.comb(n, i) for i in range(min(gain, loss)+1)) / 2**n)
        scores["paired"] = dict(positive=gain, negative=loss, tied=len(delta)-n, sign_test_p=prob)
        report[g] = scores
    report["passes_gate"] = bool(report["all"]["paired"]["sign_test_p"] < .05 and
                report["all"]["selector"]["passed"] > report["all"]["distance"]["passed"] and
                all(report[g]["selector"]["passed"] >= report[g]["distance"]["passed"] for g in BANDS))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    root, out = args.root.resolve(), args.output.resolve()
    frozen = read(root / "selection.json")
    previous = read(root / "plan.json")
    report = read(root / "summary.json")
    config, _, _ = collect.setup()
    if (not report["eligible_to_expand"] or frozen != report["selection"]
            or frozen["model_sha256"] != sha(root / "predictor.pt")
            or frozen["selector_sha256"] != sha(Path(selector.__file__))
            or frozen["plan_sha256"] != sha(root / "plan.json") or manifest(config) != previous["inputs"]):
        raise ValueError("Freeze validation failed")
    cases = list(fresh_cases())
    if {c["seed"] for c in cases} & {c["seed"] for c in previous["cases"]}:
        raise ValueError("Seed overlap")
    out.mkdir(parents=True, exist_ok=False)
    (out / "traces").mkdir()
    write(out / "plan.json", dict(cases=cases, frozen=frozen, source=str(root), runner=sha(Path(__file__)),
                                 protocol=sha(ROOT / "docs/STATION_CONFIRM_PLAN_20261212.md")))
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for row in pool.map(one, [(root, out, c, a) for c in cases for a in METHODS]):
            rows.append(row)
            if len(rows) % 24 == 0:
                print(len(rows), "/", len(cases)*3, flush=True)
    write(out / "results.json", rows)
    summary = summarize(rows, cases)
    write(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
