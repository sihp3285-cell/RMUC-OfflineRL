"""Counterfactual episode outcomes from paired single-robot simulator resets."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import math
from pathlib import Path

import numpy as np
import torch

from rm_rl.continuous_recovery.env import contains, distance
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.continuous_scratch.model import decode
from rm_rl.goal_contract7.model import load
from rm_rl.specialist7.runtime import reset_caches
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from scripts.arena.compare_recovery_stop_full import request_recovery
from .cases import (ARMS, FEATURES, HORIZON, band, make_cases, manifest, motion, read,
                    sha, weights, write)


@lru_cache(maxsize=1)
def setup():
    torch.set_num_threads(1)
    config = read(motion.CONFIG)
    motion.setup(config)
    from rmuc_arena.engine import arena_map
    arena = arena_map("rmuc2027")
    return config, motion.Geometry(arena), next(z for z in arena["zones"] if z["id"] == "red_supply")


@lru_cache(maxsize=2)
def network(name):
    return load(weights(setup()[0])[name])[0]


def public_features(p, goal, planner, zone, prior):
    route = planner.route(p, goal)
    length = 0. if not route else sum(math.dist(a, b) for a, b in zip(route, route[1:]))
    hint = planner.waypoint(p, goal) if route else None
    step = (0., 0.) if hint is None else np.subtract(hint, p)
    return list(map(float, (p[0]/28, p[1]/15, (goal[0]-p[0])/28, (goal[1]-p[1])/15,
                            distance(p, zone)/15, planner.safe.valid(p), planner.segment(p, goal),
                            bool(route), length/32, step[0]/2, step[1]/2, planner.guard.height(p), prior)))


class Proposal:
    def __init__(self, arm):
        self.arm = arm
        self.driver = "route" if arm == "hybrid" else arm
        self.hidden = None

    @torch.inference_mode()
    def predict(self, obs, task, zone):
        p = localization(obs)
        if p is None or task.phase == "failed":
            return np.zeros(2, np.float32)
        if self.arm == "hybrid" and distance(p, zone) < 4:
            self.driver = "ppo8192"
        if self.driver == "direct":
            return task.goal.copy()
        if self.driver == "route":
            hint = task.planner.waypoint(p, task.goal)
            return task.goal.copy() if hint is None else hint
        model = network(self.driver)
        if self.hidden is None:
            self.hidden = torch.zeros(1, model.hidden)
        dist, _, self.hidden = model(torch.from_numpy(obs)[None, None], self.hidden)
        return decode(dist.mean[0, 0].numpy(), obs)


class PublishedBoundary(motion.Boundary):
    """No outgoing target means no new current target in our local input history."""
    def apply(self, features, proposed, now, guard):
        previous = self.filter.current
        since = self.filter.since
        result = super().apply(features, proposed, now, guard)
        if result is None:
            self.filter.current = self.filter.pending = None
            self.filter.since = now
        elif previous is None or not np.array_equal(result, previous):
            self.filter.since = now
        else:
            self.filter.since = since
        return result


def point(p):
    return None if p is None else list(map(float, p))


def episode(case, arm):
    c, guard, zone = setup()
    reset_caches()
    side, seed = case["side"], case["seed"]
    heading = case["heading"] - (math.pi if side == "blue" else 0.)
    planner = motion.Planner(guard, side, c["lineup"]["7"])
    radar = ProtocolAdapter(RadarConfig(**c["sensor"]), side, seed + 193)
    controller = Proposal(arm)
    native = motion.NativeRun(c, side, case["xy"], heading, seed, duration=HORIZON + 5)
    try:
        fields = radar.observe(native.frame)
        while localization(fields) is None and native.frame["time"] < 3.:
            fields = radar.observe(native.step({"move": (0., 0.)}))
        if localization(fields) is None:
            raise RuntimeError("Startup position missing")
        start = native.frame["time"]
        spawn = point(canonical_xy(*native.position, side))
        startup = dict(time=start, position=spawn, heading=float(native.robot["heading"]),
                       drift_m=math.dist(case["xy"], spawn), physical_distance_m=distance(spawn, zone))
        boundary = PublishedBoundary(c, None)
        if case["last_goal"] is not None and planner.safe.valid(case["last_goal"]):
            boundary.filter.current = np.asarray(case["last_goal"], np.float32)
            boundary.filter.since = start - 1.
        if case["last_raw"] is not None:
            boundary.raw = np.asarray(case["last_raw"], np.float32)
        sdk = Path(c["app"]) / "rmuc_arena"
        move = motion.RecoveryMotion(boundary, guard, side,
                  lambda: motion.StrategyRunner(c["baseline"], str(sdk)).module.drive)
        trace = []
        streak = best = 0
        arrival = completion = None
        for step in range(HORIZON):
            now = native.frame["time"]
            base = request_recovery({"obs": boundary.vector(fields, now)}, now, 0., HORIZON + 5)["obs"]
            if step == 0:
                task = motion.supply_task(planner, base, now)
                boundary.task = task
            task.update(base, now)
            obs = np.concatenate((base, task.vector())).astype(np.float32)
            p = localization(obs)
            if step == 0:
                startup["obs_sha256"] = hashlib.sha256(obs.tobytes()).hexdigest()
                startup["band"] = band(distance(p, zone))
                startup["features"] = public_features(p, task.goal, planner, zone, bool(obs[320]))
            proposal = controller.predict(obs, task, zone)
            goal = move.prepare(base, proposal, now)
            if goal is not None and (p is None or not planner.safe.valid(goal)):
                raise ValueError("Unexpected invalid or unlocalized output")
            trace.append(dict(t=step, received=point(p), driver=controller.driver,
                              proposal=point(proposal), published=point(goal), phase=task.phase,
                              origin_has_route=bool(task.route_available), history_valid=bool(obs[320]),
                              projected=bool(boundary.last.get("projected")),
                              no_route=bool(boundary.last.get("route_unavailable")),
                              override=bool(boundary.last.get("task_override"))))
            for _ in range(20):
                frame = native.step(move.command(native.robot, native.frame))
                move.acknowledge_step(frame)
                fields = radar.observe(frame)
                position = canonical_xy(*native.position, side)
                contact = native.robot["zone_contacts"].get(side + "_supply", 0) > 0
                inside = contact and contains(position, zone)
                streak = streak + 1 if inside else 0
                best = max(streak, best)
                if inside and arrival is None:
                    arrival = round(frame["time"] - start, 2)
                if streak >= 60:
                    completion = round(frame["time"] - start, 2)
                    break
            trace[-1]["physical_after"] = point(position)
            if completion is not None or move.stop_reason is not None:
                break
        stop = None if completion is not None else move.stop_reason or "timeout"
        return dict(key=case["key"], arm=arm, startup=startup, passed=completion is not None,
                    completion_s=completion, arrival_s=arrival, dwell_s=round(best * .05, 2), stop=stop,
                    stalled=any(math.dist(a["physical_after"], b["physical_after"]) < .3
                                and all(x["phase"] == "transit" for x in trace[i:i+7])
                                for i, (a, b) in enumerate(zip(trace, trace[6:]))),
                    trace=trace)
    finally:
        native.match.close()


def one(job):
    out, case, arm = job
    path = out / case["split"] / f"{case['key']}-{arm}.json"
    if not path.exists():
        write(path, episode(case, arm))
    row = read(path)
    if row["key"] != case["key"] or row["arm"] != arm:
        raise ValueError(path)
    return dict(path=str(path.relative_to(out)), sha256=sha(path), **{k:v for k,v in row.items() if k != "trace"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("smoke", "development", "holdout"), required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    out = args.output.resolve()
    c, guard, zone = setup()
    cases = make_cases(guard, motion.Planner(guard), zone)
    plan = dict(schema=1, cases=cases, arms=list(ARMS), features=list(FEATURES), horizon=HORIZON,
                inputs=manifest(c), smoke=args.stage == "smoke")
    out.mkdir(exist_ok=True, parents=True)
    if (out / "plan.json").exists():
        if read(out / "plan.json") != plan:
            raise ValueError("Changed experiment, use a separate output directory")
    elif args.stage == "holdout" or any(out.iterdir()):
        raise ValueError("Missing frozen experiment")
    else:
        write(out / "plan.json", plan)
    if args.stage == "smoke":
        cases = [cases[0], cases[28], cases[44], cases[60]]
    elif args.stage == "development":
        cases = [r for r in cases if r["split"] != "holdout"]
    else:
        frozen = read(out / "selection.json")
        if frozen["development_sha256"] != sha(out / "development.json") or frozen["plan_sha256"] != sha(out / "plan.json"):
            raise ValueError("Selection mismatch")
        cases = [r for r in cases if r["split"] == "holdout"]
    for split in {r["split"] for r in cases}:
        (out / split).mkdir(exist_ok=True)
    jobs = [(out, r, a) for r in cases for a in ARMS]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(one, jobs):
            rows.append(row)
            if len(rows) % len(ARMS) == 0:
                if any(r["startup"] != row["startup"] for r in rows[-len(ARMS):]):
                    raise ValueError(f"Pairing failed at {row['key']}")
                if len(rows) % 20 == 0:
                    print(len(rows), "/", len(jobs), flush=True)
    if manifest(c) != plan["inputs"]:
        raise ValueError("Changed input during collection")
    write(out / f"{args.stage}.json", rows)


if __name__ == "__main__":
    main()
