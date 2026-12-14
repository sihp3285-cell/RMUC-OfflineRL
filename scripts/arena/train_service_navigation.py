"""Demonstration, GPU BC and closed-loop checks for a movement-only service task."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import hashlib
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np

from scripts.arena.prepare_service_navigation import CONFIG, PILOT_CONFIG, run_case, setup

FAMILIES = ("near", "upper", "far")
SCHEMA = "service-local-coordinate-v1"
OFFSETS = [(x, y) for x in (-1., -.5, 0., .5, 1.) for y in (-1., -.5, 0., .5, 1.)]
INPUTS = 5 + len(OFFSETS)
MAX_STEP = 1.8


def log(root, message):
    print(message, flush=True)
    with (root / "progress.log").open("a") as stream:
        print(message, file=stream, flush=True)


def dump(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layout_for(parameters, family, seed):
    base = next(x for x in parameters["layouts"] if x["id"] == family)
    rng = np.random.default_rng(seed)
    start = (np.asarray(base["start"]) + rng.uniform(-.13, .13, 2)).tolist()
    return dict(id=f"{family}-{seed}", seed=seed, start=start, exit=start,
                heading=float(math.pi / 2 + rng.uniform(-.13, .13)), required=True)


def vector(location, destination, phase, planner):
    scale = np.asarray([28., 15.])
    return np.asarray([*(location / scale), *((destination - location) / scale),
                       float(phase == "exit"),
                       *(float(planner.safe.valid(location + [dx, dy])) for dx, dy in OFFSETS)],
                      np.float32)


def network(torch):
    return torch.nn.Sequential(torch.nn.Linear(INPUTS, 64), torch.nn.ReLU(),
                               torch.nn.Linear(64, 64), torch.nn.ReLU(),
                               torch.nn.Linear(64, 2), torch.nn.Tanh())


def collect_labels(trace_path, planner):
    with gzip.open(trace_path, "rt") as stream:
        steps = list(map(json.loads, stream))
    inputs, targets = [], []
    for index, row in enumerate(steps):
        phase, location = row["phase"], row["received_xy"]
        if location is None or phase not in ("approach", "exit"):
            continue
        location = np.asarray(location)
        destination = np.asarray(row["task_goal"])
        if math.dist(location, destination) <= .55:
            continue
        target = None
        for future in steps[index + 1:index + 4]:
            if future["phase"] != phase:
                break
            point = np.asarray(future["position"])
            if (.30 <= math.dist(location, point) <= MAX_STEP
                and planner.safe.valid(point) and planner.segment(location, point, True)):
                target = point
        if target is not None:
            inputs.append(vector(location, destination, phase, planner))
            targets.append((target - location) / MAX_STEP)
    return inputs, targets


def worker(config, parameters, layout, side, output, checkpoint=None):
    setup(config)
    selector = None
    if checkpoint:
        import torch
        torch.set_num_threads(1)
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["schema"] != SCHEMA:
            raise ValueError("Unexpected checkpoint schema")
        model = network(torch)
        model.load_state_dict(state["model"])
        model.eval()

        def selector(location, destination, phase, planner):
            with torch.inference_mode():
                delta = model(torch.from_numpy(vector(location, destination, phase, planner))).numpy()
            proposal = np.asarray(location + delta * MAX_STEP, dtype=np.float32)
            if (math.dist(location, proposal) < .25 or not planner.safe.valid(proposal)
                or not planner.segment(location, proposal, True)):
                return destination, False
            return proposal, True
    return run_case(config, parameters, layout, side, output, selector=selector)


def run_pairs(pool, root, config, parameters, layouts, output, stage, checkpoint=None):
    output.mkdir(parents=True, exist_ok=True)
    futures = {pool.submit(worker, config, parameters, layout, side, output, checkpoint):
               (layout["id"], side) for layout in layouts for side in ("red", "blue")}
    results = []
    for future in as_completed(futures):
        key = futures[future]
        row = future.result()
        results.append(row)
        log(root, f"{stage} {key[0]} {key[1]} {'通过' if row['completed'] else '失败'} "
            f"{row['elapsed_s']:.2f}s，模型选点 {row['model_selected_frames']} 帧")
    return sorted(results, key=lambda r: (r["layout"], r["side"]))


def collect(root, config, parameters):
    from rm_rl.continuous_scratch.geometry import Geometry
    from rm_rl.goal_contract7.navigation import Planner
    setup(config)
    from rmuc_arena.engine import arena_map
    output = root / "demonstrations"
    output.mkdir()
    start, end = parameters["reserved_seed_ranges"]["demonstrations"]
    selected, attempts = [], []
    counts = {k: 0 for k in FAMILIES}
    seed = start
    log(root, "采集开始 · 12 个成对布局目标，近程、上侧绕行、远程各 4 个")
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        while min(counts.values()) < 4 and seed + 2 < end and len(attempts) < 48:
            layouts = []
            slots = dict(counts)
            while len(layouts) < 6 and min(slots.values()) < 4:
                family = min(FAMILIES, key=slots.get)
                layouts.append(layout_for(parameters, family, seed))
                slots[family] += 1
                seed += 1
            rows = run_pairs(pool, root, config, parameters, layouts, output, "示范")
            attempts.extend(rows)
            for layout in layouts:
                group = [r for r in rows if r["layout"] == layout["id"]]
                if all(r["completed"] for r in group):
                    counts[layout["id"].rsplit("-", 1)[0]] += 1
                    selected.extend(group)
            dump(output / "attempts.json", attempts)
    assert all(x == 4 for x in counts.values()), f"Demonstration coverage gate failed: {counts}"
    inputs, targets, groups = [], [], []
    for row in selected:
        planner = Planner(Geometry(arena_map("rmuc2027")), row["side"], config["lineup"]["7"])
        trace = output / row["trace"]
        assert sha(trace) == row["trace_sha256"]
        x, y = collect_labels(trace, planner)
        if len(x) < 3:
            raise ValueError(f"Too few local motion labels in {trace}: {len(x)}")
        inputs.extend(x)
        targets.extend(y)
        groups.extend([row["seed"]] * len(x))
    x, y = np.asarray(inputs, np.float32), np.asarray(targets, np.float32)
    assert x.shape == (len(y), INPUTS) and y.shape[1:] == (2,)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    dataset = output / "dataset.npz"
    np.savez_compressed(dataset, inputs=x, targets=y, layout_seed=np.asarray(groups))
    dump(output / "manifest.json", dict(schema=SCHEMA, attempted_episodes=len(attempts),
         selected_episodes=len(selected), selected=selected, labels=len(y), families=counts,
         label_source="farthest nearby actually reached position within the same motion phase and three decisions",
         dataset_sha256=sha(dataset), uses_heldout=False))
    log(root, f"采集完成 · {len(selected)}/{len(attempts)} 条选入，{len(y)} 个局部选点标签")


def train(root, epochs):
    import torch
    torch.manual_seed(36118)
    if not torch.cuda.is_available():
        raise RuntimeError("此进程未检测到 CUDA，已停止训练")
    device = torch.device("cuda:0")
    probe = torch.ones(4, device=device).sum().item()
    assert probe == 4.
    log(root, f"GPU 张量检查通过 · {torch.cuda.get_device_name(device)}")
    output = root / "demonstrations"
    manifest = json.loads((output / "manifest.json").read_text())
    dataset = output / "dataset.npz"
    if manifest["schema"] != SCHEMA or sha(dataset) != manifest["dataset_sha256"]:
        raise ValueError("Demonstration receipt mismatch")
    with np.load(dataset) as arrays:
        x = torch.as_tensor(arrays["inputs"], device=device)
        y = torch.as_tensor(arrays["targets"], device=device)
    model = network(torch).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    updates, losses = 0, []
    for epoch in range(1, epochs + 1):
        for batch in torch.randperm(len(x), device=device).split(64):
            error = torch.nn.functional.smooth_l1_loss(model(x[batch]), y[batch])
            if not bool(torch.isfinite(error)):
                raise ValueError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            error.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            updates += 1
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            with torch.inference_mode():
                error_m = torch.linalg.vector_norm((model(x) - y) * MAX_STEP, dim=-1).mean().item()
            row = dict(epoch=epoch, updates=updates, mean_training_waypoint_error_m=error_m)
            losses.append(row)
            dump(root / "training_progress.json", losses)
            log(root, f"BC {epoch}/{epochs} 轮 · {updates} 次更新 · 训练集选点误差 {error_m:.3f} 米")
    checkpoint = root / "bc.pt"
    torch.save(dict(schema=SCHEMA, model={key: value.cpu() for key, value in model.state_dict().items()},
                    updates=updates, epochs=epochs, dataset_sha256=manifest["dataset_sha256"]), checkpoint)
    dump(root / "training.json", dict(updates=updates, epochs=epochs,
                                     gpu=torch.cuda.get_device_name(device), checkpoint_sha256=sha(checkpoint)))
    log(root, f"BC 权重已保存 · {checkpoint.name}")


def evaluate(root, config, parameters):
    output = root / "development"
    output.mkdir()
    checkpoint = root / "bc.pt"
    training = json.loads((root / "training.json").read_text())
    assert sha(checkpoint) == training["checkpoint_sha256"]
    start, _ = parameters["reserved_seed_ranges"]["development"]
    layouts = [layout_for(parameters, family, start + i) for i, family in enumerate(FAMILIES)]
    with ProcessPoolExecutor(max_workers=4, mp_context=mp.get_context("spawn")) as pool:
        rule = run_pairs(pool, root, config, parameters, layouts, output / "rule", "规则")
        bc = run_pairs(pool, root, config, parameters, layouts, output / "bc", "BC", checkpoint)
    assert [(r["layout"], r["side"]) for r in bc] == [(r["layout"], r["side"]) for r in rule]
    rule_passes, bc_passes = (sum(r["completed"] for r in group) for group in (rule, bc))
    active = sum(r["model_selected_frames"] for r in bc)
    dump(root / "evaluation.json", dict(comparison="matched development", rule_passes=rule_passes,
         bc_passes=bc_passes, bc_selected_frames=active, conditions=len(bc), heldout_used=False,
         rule=rule, bc=bc))
    log(root, f"开发验证结束 · 规则 {rule_passes}/{len(rule)}，BC {bc_passes}/{len(bc)}，"
        f"通过选点校验 {active} 帧。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "train", "evaluate"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args()
    root = args.out.resolve()
    config, parameters = (json.loads(p.read_text()) for p in (CONFIG, PILOT_CONFIG))
    try:
        if args.stage == "collect":
            collect(root, config, parameters)
        elif args.stage == "train":
            train(root, args.epochs)
        else:
            evaluate(root, config, parameters)
    except Exception as error:
        log(root, f"{args.stage} 停止 · {type(error).__name__}: {error}")
        raise


if __name__ == "__main__":
    main()
