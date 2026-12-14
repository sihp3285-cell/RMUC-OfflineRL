"""Route-constrained imitation and paired Arena service-navigation validation."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scripts.arena.prepare_service_navigation import CONFIG, PILOT_CONFIG, ROOT, run_case, setup
from scripts.arena.train_service_navigation import (
    FAMILIES, MAX_STEP, dump, layout_for, log, network, sha, vector,
)

PRIOR = ROOT / "rm_runs/service_navigation_bc_20261118"
SCHEMA = "service-route-lookahead-v2"
LOOKAHEAD = (.65, 1.25, 2.10)
MODES = ("direct_rule", "old_bc", "route_rule", "route_bc")


def route_choices(location, destination, planner):
    if planner.segment(location, destination):
        return None
    route = planner.route(location, destination)
    if route is None:
        return None
    reachable = [point for point in route[1:] if planner.safe.valid(point)
                 and .28 <= math.dist(location, point) <= LOOKAHEAD[-1]
                 and planner.segment(location, point, True)]
    if not reachable:
        return None
    choices = []
    for limit in LOOKAHEAD:
        choices.append(next((p for p in reversed(reachable)
                             if math.dist(location, p) <= limit), reachable[0]))
    return np.asarray(choices, dtype=np.float32)


def inputs(location, destination, phase, planner, choices):
    return np.concatenate([vector(location, destination, phase, planner),
                           ((choices - location) / LOOKAHEAD[-1]).ravel()]).astype(np.float32)


def model_v2(torch):
    return torch.nn.Sequential(torch.nn.Linear(36, 32), torch.nn.ReLU(),
                               torch.nn.Linear(32, len(LOOKAHEAD)))


class RouteSelector:
    def __init__(self, model=None):
        self.model = model
        self.reset()

    def reset(self):
        self.phase = None
        self.target = None
        self.retained = 0
        self.model_selected = False
        self.fallback = False

    def __call__(self, location, goal, phase, planner):
        if phase != self.phase:
            self.reset()
            self.phase = phase
        if self.fallback:
            return goal, False
        if self.target is not None and math.dist(location, self.target) > .32:
            self.retained += 1
            if self.retained < 3 and planner.segment(location, self.target, True):
                return self.target, self.model_selected
            self.fallback = True
            return goal, False
        choices = route_choices(location, goal, planner)
        if choices is None:
            return goal, False
        index = len(choices) - 1
        self.model_selected = self.model is not None and not np.allclose(choices, choices[0])
        if self.model_selected:
            row = inputs(location, goal, phase, planner, choices)
            index = int(self.model(row).argmax())
        self.target, self.retained = choices[index], 0
        return self.target, self.model_selected


def collect(root, config):
    from rm_rl.continuous_scratch.geometry import Geometry
    from rm_rl.goal_contract7.navigation import Planner

    setup(config)
    from rmuc_arena.engine import arena_map

    directory = PRIOR / "demonstrations"
    manifest = json.loads((directory / "manifest.json").read_text())
    x, y, seeds = [], [], []
    for entry in manifest["selected"]:
        file = directory / entry["trace"]
        assert sha(file) == entry["trace_sha256"]
        planner = Planner(Geometry(arena_map("rmuc2027")), entry["side"], config["lineup"]["7"])
        with gzip.open(file, "rt") as stream:
            steps = list(map(json.loads, stream))
        for i, row in enumerate(steps[:-1]):
            location = row["received_xy"]
            phase = row["phase"]
            if location is None or phase not in ("approach", "exit"):
                continue
            location = np.asarray(location)
            destination = np.asarray(row["task_goal"])
            choices = route_choices(location, destination, planner)
            if choices is None or np.allclose(choices, choices[0]):
                continue
            future = next((np.asarray(r["position"]) for r in steps[i + 1:i + 4]
                           if r["phase"] == phase and math.dist(location, r["position"]) >= .30), None)
            if future is None:
                continue
            distances = np.linalg.norm(choices - future, axis=-1)
            best = np.flatnonzero(np.isclose(distances, distances.min(), atol=1e-5))
            y.append(int(best[-1]))
            x.append(inputs(location, destination, phase, planner, choices))
            seeds.append(entry["seed"])
    assert len(x) >= 12 and len(set(y)) >= 2, (len(x), np.bincount(y))
    dataset = root / "route_dataset.npz"
    np.savez_compressed(dataset, inputs=np.asarray(x), targets=np.asarray(y), layout_seed=np.asarray(seeds))
    dump(root / "data_receipt.json", dict(schema=SCHEMA, labels=len(y), classes=np.bincount(y, minlength=3).tolist(),
         seeds=sorted(set(seeds)), sha256=sha(dataset), source=str(directory), heldout_used=False))
    log(root, f"路线数据 · {len(y)} 个选点标签，来自 {len(set(seeds))} 个布局")


def train(root):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the planned BC run")
    assert torch.ones(4, device="cuda").sum().item() == 4.
    log(root, f"已通过 CUDA 张量检查 · {torch.cuda.get_device_name(0)}")
    torch.manual_seed(36119)
    dataset = root / "route_dataset.npz"
    receipt = json.loads((root / "data_receipt.json").read_text())
    assert sha(dataset) == receipt["sha256"]
    with np.load(dataset) as arrays:
        x = torch.as_tensor(arrays["inputs"], device="cuda")
        y = torch.as_tensor(arrays["targets"], device="cuda")
    model = model_v2(torch).cuda().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    history = []
    updates = 0
    for epoch in range(1, 61):
        for indices in torch.randperm(len(x), device="cuda").split(32):
            loss = torch.nn.functional.cross_entropy(model(x[indices]), y[indices])
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            updates += 1
        if epoch == 1 or epoch % 10 == 0:
            with torch.inference_mode():
                accuracy = (model(x).argmax(dim=-1) == y).float().mean().item()
            history.append(dict(epoch=epoch, updates=updates, training_accuracy=accuracy))
            log(root, f"BC {epoch}/60 · 更新 {updates} 次 · 训练集选点分类正确率 {accuracy:.1%}")
    checkpoint = root / "route_bc.pt"
    torch.save(dict(schema=SCHEMA, model={k:v.cpu() for k,v in model.state_dict().items()}), checkpoint)
    dump(root / "training.json", dict(gpu=torch.cuda.get_device_name(0), updates=updates,
         history=history, checkpoint_sha256=sha(checkpoint)))


def worker(root, config, params, layout, side, mode, stage):
    setup(config)
    selector = None
    if mode in ("old_bc", "route_bc"):
        import torch
        torch.set_num_threads(1)
        file = PRIOR / "bc.pt" if mode == "old_bc" else root / "route_bc.pt"
        bc = network(torch) if mode == "old_bc" else model_v2(torch)
        bc.load_state_dict(torch.load(file, map_location="cpu", weights_only=True)["model"])
        bc.eval()

        def apply(row):
            with torch.inference_mode():
                return bc(torch.from_numpy(row)).numpy()
        if mode == "old_bc":
            def selector(location, destination, phase, planner):
                delta = apply(vector(location, destination, phase, planner))
                proposal = np.asarray(location + delta * MAX_STEP, dtype=np.float32)
                if (math.dist(location, proposal) < .25 or not planner.safe.valid(proposal)
                    or not planner.segment(location, proposal, True)):
                    return destination, False
                return proposal, True
        else:
            selector = RouteSelector(apply)
    elif mode == "route_rule":
        selector = RouteSelector()
    output = root / stage / mode
    output.mkdir(parents=True, exist_ok=True)
    result = run_case(config, params, layout, side, output, selector,
                      full_duration=420 if stage == "full" else None)
    return dict(variant=mode, **result)


def evaluate(root, config, params, stage):
    if stage in ("ablation", "development"):
        offset = 0 if stage == "ablation" else 20
        first, last = params["reserved_seed_ranges"]["development"]
        assert first + offset + len(FAMILIES) <= last
        jobs = [layout_for(params, family, first + offset + i)
                for i, family in enumerate(FAMILIES)]
        variants = MODES[:-1] if stage == "ablation" else MODES
    else:
        first, _ = params["reserved_seed_ranges"]["development"]
        jobs = [layout_for(params, family, first + 40 + i)
                for i, family in enumerate(("upper", "far"))]
        variants = MODES
    results = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as pool:
        futures = [pool.submit(worker, root, config, params, layout, side, variant, stage)
                   for layout in jobs for side in ("red", "blue") for variant in variants]
        for future in as_completed(futures):
            row = future.result()
            results.append(row)
            log(root, f"{stage} · {row['variant']} · {row['layout']} {row['side']} · "
                f"{'通过' if row['completed'] else '失败'} {row['elapsed_s']:.2f}s · 模型选点 {row['model_selected_frames']}")
    if stage == "full":
        assert all(row["full_duration_s"] == 420. for row in results)
    dump(root / f"{stage}.json", dict(no_shooting=True, heldout_used=False, rows=results))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "ablation", "train", "development", "full"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config, parameters = [json.loads(path.read_text()) for path in (CONFIG, PILOT_CONFIG)]
    if args.stage == "collect":
        collect(root, config)
    elif args.stage == "train":
        train(root)
    else:
        evaluate(root, config, parameters, args.stage)


if __name__ == "__main__":
    main()
