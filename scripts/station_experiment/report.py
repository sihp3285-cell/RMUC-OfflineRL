"""Evaluate a frozen one-time choice using the paired counterfactual outcomes."""
import argparse
from collections import Counter
import math
from pathlib import Path

import numpy as np

from . import selector as s


def metrics(rows, arms, indices, fixed, horizon):
    selected = [batch[i] for (_, batch), i in zip(rows, indices)]
    ref = [batch[fixed] for _, batch in rows]
    return dict(n=len(rows), passed=sum(r["passed"] for r in selected),
                gained=sum(a["passed"] and not b["passed"] for a, b in zip(selected, ref)),
                lost=sum(b["passed"] and not a["passed"] for a, b in zip(selected, ref)),
                mean_capped_s=float(np.mean([r["completion_s"] or horizon for r in selected])),
                stalled=sum(r["stalled"] for r in selected),
                failures=Counter(r["stop"] for r in selected if not r["passed"]),
                selected=Counter(arms[int(i)] for i in indices))


def summarize(rows, plan, frozen, root):
    arms, horizon = plan["arms"], plan["horizon"]
    features, labels = s.arrays(rows, horizon)
    fixed = arms.index(frozen["fixed"])
    result = {a: metrics(rows, arms, [i]*len(rows), fixed, horizon) for i, a in enumerate(arms)}
    result["oracle"] = int(labels[..., 0].max(1).sum())
    result["mixed"] = int((np.ptp(labels[..., 0], axis=1) > 0).sum())
    if frozen["trained"]:
        pred = s.predict(root, frozen, features)
        indices = s.choices(pred)
        result["selector"] = metrics(rows, arms, indices, fixed, horizon)
        result["selector"]["brier"] = float(np.mean((pred[..., 0]-labels[..., 0])**2))
        result["selector"]["prior_brier"] = float(np.mean((np.asarray(frozen["prior"])-labels[..., 0])**2))
    return result


def failure_info(root, row):
    trace = s.read(root / row["path"])["trace"]
    initial = row["startup"]["position"]
    excursion = max(math.dist(initial, t["physical_after"]) for t in trace)
    count = sum(t["published"] is not None for t in trace)
    if not count and any(t["no_route"] for t in trace):
        category = "no_published_route"
    elif count and excursion < .3:
        category = "published_but_stationary"
    elif row["arrival_s"] is not None:
        category = "insufficient_dwell"
    else:
        category = row["stop"]
    return dict(reason=category, max_displacement_m=excursion, published=count)


def report(root):
    plan, frozen = s.read(root / "plan.json"), s.read(root / "selection.json")
    if (frozen["selector_sha256"] != s.sha(Path(s.__file__))
            or frozen["development_sha256"] != s.sha(root / "development.json")
            or frozen["plan_sha256"] != s.sha(root / "plan.json")):
        raise ValueError("Changed selection")
    data = s.check_pairs(root, plan, "development") + s.check_pairs(root, plan, "holdout")
    result = dict(selection=frozen, holdout_sha256=s.sha(root / "holdout.json"))
    for split in ("history", "train", "dev", "holdout"):
        rows = [(c, r) for c, r in data if c["split"] == split]
        groups = {"all": rows}
        for group in ("near", "mid", "far"):
            groups[group] = [p for p in rows if p[0]["group"] == group]
        if split == "history":
            groups["first"] = [p for p in rows if p[0]["source"]["first_for_game"]]
            groups["reentry"] = [p for p in rows if not p[0]["source"]["first_for_game"]]
        section = {key: summarize(subset, plan, frozen, root) for key, subset in groups.items() if subset}
        section["band_changes"] = [c["key"] for c, r in rows if c["group"] != r[0]["startup"]["band"]]
        section["all_failed"] = {c["key"]: {r["arm"]: failure_info(root, r) for r in batch}
                                 for c, batch in rows if not any(r["passed"] for r in batch)}
        if frozen["trained"]:
            x, y = s.arrays(rows, plan["horizon"])
            pred = s.predict(root, frozen, x)
            indices = s.choices(pred)
            section["choices"] = [dict(key=c["key"], arm=plan["arms"][i],
                                       probabilities=pred[j, :, 0].tolist(), passed=batch[i]["passed"])
                                  for j, ((c, batch), i) in enumerate(zip(rows, indices))]
            if split == "holdout":
                fixed = plan["arms"].index(frozen["fixed"])
                paired = {}
                for i, (c, _) in enumerate(rows):
                    diff = y[i, indices[i], 0] - y[i, fixed, 0]
                    paired.setdefault(c["seed"], []).append(float(diff))
                if len(paired) != 18 or any(len(v) != 2 for v in paired.values()):
                    raise ValueError("Incomplete paired holdout")
                delta = np.asarray([np.mean(v) for v in paired.values()])
                rng = np.random.default_rng(20261212)
                means = rng.choice(delta, (10000, len(delta)), replace=True).mean(1)
                section["layout_delta"] = dict(n=len(delta), positive=int((delta > 0).sum()),
                      negative=int((delta < 0).sum()), tied=int((delta == 0).sum()),
                      mean=float(delta.mean()), bootstrap95=np.quantile(means, [.025, .975]).tolist())
                result["eligible_to_expand"] = bool(delta.mean() > 0 and all(
                    section[g]["selector"]["passed"] >= section[g][frozen["fixed"]]["passed"]
                    for g in ("near", "mid", "far")))
        result[split] = section
    result.setdefault("eligible_to_expand", False)
    result["episodes"] = sum(len(batch) for _, batch in data)
    result["decisions"] = sum(len(s.read(root / r["path"])["trace"]) for _, rows in data for r in rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    summary = report(args.folder)
    s.save(args.folder / "summary.json", summary)
    for part in ("history", "train", "dev", "holdout"):
        r = summary[part]["all"]
        print(part, {k: v["passed"] if isinstance(v, dict) else v for k, v in r.items()})
