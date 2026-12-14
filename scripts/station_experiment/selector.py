"""Fit an episode-level predictor from paired navigation outcomes, never from log identities."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

SEEDS = (812, 913, 1014)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def check_pairs(root, plan, stage):
    if plan["smoke"]:
        raise ValueError("Smoke records are excluded")
    rows = read(root / f"{stage}.json")
    index = {(r["key"], r["arm"]): r for r in rows}
    cases = [c for c in plan["cases"] if (c["split"] == "holdout") == (stage == "holdout")]
    if len(index) != len(rows) or len(rows) != len(cases) * len(plan["arms"]):
        raise ValueError("Missing or duplicate outcome")
    paired = []
    for c in cases:
        batch = [index[c["key"], arm] for arm in plan["arms"]]
        initial = batch[0]["startup"]
        for r in batch:
            receipt = root / c["split"] / f"{c['key']}-{r['arm']}.json"
            if sha(receipt) != r["sha256"] or initial != r["startup"]:
                raise ValueError("Mismatched receipt or startup")
            actual = read(receipt)
            trace = actual.pop("trace")
            if not trace or any(r[k] != v for k, v in actual.items()):
                raise ValueError("Mismatched label")
            if r["passed"] != (r["dwell_s"] >= 3) or r["passed"] != (r["completion_s"] is not None):
                raise ValueError("Inconsistent completion")
            for t in trace:
                if t["published"] is not None and (t["received"] is None or t["no_route"]):
                    raise ValueError("Unexpected output")
            for a, b in zip(trace, trace[1:]):
                if (a["published"] is not None) != b["history_valid"]:
                    raise ValueError("Uncommitted history")
        paired.append((c, batch))
    return paired


def arrays(paired, horizon):
    features = np.asarray([rows[0]["startup"]["features"] for _, rows in paired], np.float32)
    labels = np.asarray([[[r["passed"], (r["completion_s"] or horizon) / horizon, r["stalled"]]
                          for r in rows] for _, rows in paired], np.float32)
    if not np.isfinite(features).all() or not np.isfinite(labels).all():
        raise ValueError("Nonfinite data")
    return features, labels


def gate(success):
    best = int(success.sum(0).max())
    oracle = int(success.max(1).sum())
    mixed = int((success.max(1) != success.min(1)).sum())
    return dict(best=best, oracle=oracle, mixed=mixed, n=len(success),
                passed=bool(mixed >= 8 and oracle - best >= 3))


def best_fixed(labels):
    return min(range(labels.shape[1]),
               key=lambda a: (-labels[:, a, 0].sum(), labels[:, a, 1].sum(), a))


def normalize(x, mean, std):
    # Unobserved binary states must not act through random untrained weights at evaluation.
    return torch.where(std > 1e-6, (x - mean) / std.clamp_min(.05), 0.)


def model(width, arms):
    return nn.Sequential(nn.Linear(width, 16), nn.Tanh(), nn.Linear(16, arms * 3),
                         nn.Unflatten(-1, (arms, 3)))


def fit(x, y, dx, dy, seed):
    torch.manual_seed(seed)
    net = model(x.shape[1], y.shape[1]).to(x.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.01, weight_decay=.01)
    best, snapshot, epoch = float("inf"), None, None
    curve = []
    for i in range(1, 201):
        logits = net(x)
        loss = F.binary_cross_entropy_with_logits(logits[..., 0], y[..., 0])
        loss += .25 * F.smooth_l1_loss(logits[..., 1].sigmoid(), y[..., 1])
        loss += .25 * F.binary_cross_entropy_with_logits(logits[..., 2], y[..., 2])
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite predictor")
        opt.zero_grad()
        loss.backward()
        opt.step()
        with torch.no_grad():
            brier = float((net(dx)[..., 0].sigmoid() - dy[..., 0]).square().mean())
        curve.append([i, float(loss.detach()), brier])
        if brier < best:
            best, snapshot, epoch = brier, copy.deepcopy(net.state_dict()), i
    return {k: t.cpu() for k, t in snapshot.items()}, dict(seed=seed, epoch=epoch, dev_brier=best, curve=curve)


def predict(root, selection, features):
    path = root / "predictor.pt"
    if sha(path) != selection["model_sha256"]:
        raise ValueError("Changed predictor")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    net = model(len(payload["features"]), len(payload["arms"]))
    x = normalize(torch.as_tensor(features), payload["mean"], payload["std"])
    predictions = []
    with torch.inference_mode():
        for state in payload["states"]:
            net.load_state_dict(state)
            predictions.append(net(x).sigmoid().numpy())
    return np.mean(predictions, axis=0)


def choices(predictions):
    return np.asarray([min(range(len(row)), key=lambda i: (-row[i, 0], row[i, 1], i))
                       for row in predictions])


def prepare(root):
    plan = read(root / "plan.json")
    if (root / "holdout").exists() or (root / "selection.json").exists():
        raise ValueError("Experiment already frozen")
    data = check_pairs(root, plan, "development")
    train = [p for p in data if p[0]["split"] == "train"]
    dev = [p for p in data if p[0]["split"] == "dev"]
    if len(train) != 48 or len(dev) != 24 or len({c["seed"] for c, _ in train}) != len(train):
        raise ValueError("Unexpected split")
    seeds = {name: {c["seed"] for c in plan["cases"] if c["split"] == name}
             for name in ("train", "dev", "holdout")}
    if sum(map(len, seeds.values())) != len(set.union(*seeds.values())):
        raise ValueError("Shared seed across splits")
    x, y = arrays(train, plan["horizon"])
    dx, dy = arrays(dev, plan["horizon"])
    result = dict(plan_sha256=sha(root / "plan.json"), development_sha256=sha(root / "development.json"),
                  selector_sha256=sha(Path(__file__)), gate=gate(y[..., 0]), fixed=plan["arms"][best_fixed(dy)],
                  prior=y[..., 0].mean(0).tolist(), trained=False)
    return plan, result, (x, y, dx, dy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    root = args.folder
    plan, result, data = prepare(root)
    if not args.check:
        if result["gate"]["passed"]:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA required for the three fits")
            x, y, dx, dy = [torch.from_numpy(a).cuda() for a in data]
            mean, std = x.mean(0), x.std(0, unbiased=False)
            fits = [fit(normalize(x, mean, std), y, normalize(dx, mean, std), dy, seed) for seed in SEEDS]
            path = root / "predictor.pt"
            torch.save(dict(mean=mean.cpu(), std=std.cpu(), states=[f[0] for f in fits],
                            arms=plan["arms"], features=plan["features"]), path)
            save(root / "training.json", [f[1] for f in fits])
            result.update(trained=True, constant_features=[k for k, st in zip(plan["features"], std.tolist()) if st <= 1e-6],
                          gpu=torch.cuda.get_device_name(0), model_sha256=sha(path),
                          epochs=[f[1]["epoch"] for f in fits], seeds=SEEDS)
        save(root / "selection.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
