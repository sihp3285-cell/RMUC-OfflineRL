"""Paired cancellation checks with existing navigation in an unarmed Arena."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rm_rl.adaptive_cross7.ingress_v5 import IngressTask
from rm_rl.adaptive_cross7.navigation import CrossPlanner, install_cross_executor
from rm_rl.continuous_scratch.geometry import Geometry
from rm_rl.goal_contract7.boundary import Boundary
from rm_rl.goal_contract7.navigation import Planner, install_executor
from rm_rl.recovery_motion_stop import RecoveryMotion
from rm_rl.recovery_supervisor7.boundary import Boundary as RepairBoundary
from rm_rl.recovery_supervisor7.resources import ResourceDemand
from rm_rl.recovery_supervisor7.tasks import SupplyTask
from rm_rl.specialist7.runtime import setup
from rm_rl.waypoint.protocol27 import FIELD_INDEX, FIELDS, FEATURE_DIM
from rm_rl.waypoint.radar import canonical_xy
from rm_rl.waypoint.teachers import StrategyRunner
from scripts.arena.audit_recovery_handoffs import audit_game

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/radar/adaptive_cross7_engineering_fresh_v1.json"
HUNTER = ROOT / ("rm_runs/radar27_adaptive_cross7_staged_full_v3/games/cross/"
                 "gemini38_2027_hunter-20172017-blue")


def features(side, position, located=True, alive=True):
    """Bench inputs, with recovery demand held fixed by the scenario."""
    fields = {
        "ally.7.x": canonical_xy(*position, side)[0],
        "ally.7.y": canonical_xy(*position, side)[1],
        "ally.7.hp": 100, "ally.7.max_hp": 400, "ally.7.allowance": 120,
        "ally.7.alive": int(alive),
    }
    result = np.zeros(FEATURE_DIM, dtype=np.float32)
    for name, number in fields.items():
        i = FIELD_INDEX[name]
        result[3*i:3*i+2] = [number / FIELDS[i].scale, 1.]
    if not located:
        for axis in ("x", "y"):
            result[3*FIELD_INDEX["ally.7." + axis] + 1] = 0.
    return result


class NativeRun:
    def __init__(self, config, side, start, heading=None, seed=971, duration=60):
        from rmuc_arena.engine import Match
        from rmuc_arena.models import mirrored_lineups

        self.side = side
        robots = {f"{team}-{slot}": {"ammo": 0} for team in ("red", "blue")
                  for slot in (1, 3, 4, 6, 7)}
        x, y = canonical_xy(*start, side)
        robots[f"{side}-7"].update(x=x, y=y)
        if heading is not None:
            robots[f"{side}-7"].update(heading=heading, aim=heading)
        self.match = Match(seed=seed, duration=duration, map_name="rmuc2027",
                           lineups=mirrored_lineups(config["lineup"], "2027"),
                           training_scenario={"robots": robots})
        self.frame = self.match.snapshot()

    @property
    def robot(self):
        return next(r for r in self.frame["robots"]
                    if r["team"] == self.side and int(r["slot"]) == 7)

    @property
    def position(self):
        return self.robot["x"], self.robot["y"]

    def step(self, fields):
        tick = self.frame["tick"]
        command = {**fields, "move": list(map(float, fields["move"])), "fire": False}
        commands = {self.side: {"7": command}}
        self.frame = self.match.step(commands)
        assert self.frame["tick"] > tick
        assert not self.frame["projectiles"]
        return self.frame


def build_drive(config, side, planner, boundary, use_ingress=False):
    sdk = Path(config["app"]) / "rmuc_arena"
    executor = SimpleNamespace(module=StrategyRunner(config["baseline"], sdk).module)
    env = SimpleNamespace(executors={side: executor}, executor=executor,
                          planner=planner, side=side, command=boundary,
                          execution_counts=Counter())
    install_executor(env)
    if use_ingress:
        install_cross_executor(env)
    return env


def supply_task(planner, obs, now):
    demand = ResourceDemand()
    assert demand.update(obs, now)
    return SupplyTask(planner, now, demand)


def exercise(config, side, style, failure):
    start = (5., 3.)
    run = NativeRun(config, side, start)
    try:
        guard = Geometry(run.match.arena)
        planner = Planner(guard, side, config["lineup"]["7"])
        obs = features(side, run.position)
        task = supply_task(planner, obs, 0.)
        boundary = RepairBoundary(config, task) if style == "resources_return" else Boundary(config, task)

        def new_drive():
            return build_drive(config, side, planner, boundary).executor.module.drive

        stop = RecoveryMotion(boundary, guard, side, new_drive) if style == "candidate" else None
        old_drive = None if stop else new_drive()
        memory = {}
        observations = []

        def advance(proposed, count, located=True, alive=True, after_failure=False):
            start_position = run.position
            obs = features(side, start_position, located, alive)
            if located and alive:
                boundary.task.update(obs, run.frame["time"])
            if stop:
                effective = stop.prepare(obs, proposed, run.frame["time"])
            else:
                effective = (boundary.apply(obs, proposed, run.frame["time"], guard)
                             if located and alive else None)
            command_nonzero = 0
            points = []
            for _ in range(count):
                if stop:
                    command = stop.command(run.robot, run.frame)
                    if stop.stop_sent_tick == run.frame["tick"]:
                        stop.acknowledge_step(run.frame)
                        assert stop.stop_ack_tick is None
                else:
                    goal = run.position if effective is None else canonical_xy(*map(float, effective), side)
                    command = old_drive(run.robot, goal, run.frame, memory, .08)
                command_nonzero += math.hypot(*command.get("move", (0., 0.))) > .01
                frame = run.step(command)
                if stop:
                    stop.acknowledge_step(frame)
                points.append(run.position)
            observations.append(dict(
                effective_goal=None if effective is None else list(map(float, effective)),
                original_request=list(map(float, proposed)), after_failure=after_failure,
                start_position=list(start_position), end_position=list(points[-1]),
                command_nonzero=command_nonzero,
                max_displacement_m=max(math.dist(start_position, p) for p in points),
                cache_cleared=boundary.filter.current is None and boundary.filter.pending is None,
            ))

        # Same valid coordinate stream for legacy and candidate. Failure, liveness
        # and localization signals are injected at the task/observation interface.
        advance((8., 3.), 15)
        assert observations[-1]["max_displacement_m"] > .1
        if failure == "task_failed":
            task.phase, task.failure = "failed", "no_net_progress"
        if stop:
            # A pending request must be cleared together with the active goal.
            boundary.filter.pending = np.asarray([8., 3.])
            before = features(side, run.position, failure != "missing_localization",
                              failure != "inactive")
            stop.prepare(before, (8., 3.), run.frame["time"])
            fresh = supply_task(planner, features(side, run.position), run.frame["time"])
            try:
                stop.rearm(fresh, features(side, run.position), run.frame["time"])
            except RuntimeError:
                pass
            else:
                raise AssertionError("Rearmed without backend acknowledgement")
        for _ in range(5):
            advance((8., 3.), 10, failure != "missing_localization",
                    failure != "inactive", after_failure=True)
        # Later good telemetry and a stale proposal cannot rearm the candidate.
        advance((8., 3.), 10, after_failure=True)
        failures = list(observations[1:])
        if stop:
            assert all(row["effective_goal"] is None and row["cache_cleared"] for row in failures)
            assert sum(row["command_nonzero"] for row in failures) == 0
            assert observations[-1]["max_displacement_m"] < .03
            assert [event["event"] for event in stop.events] == ["stop_requested", "stop_acknowledged"]
            before = features(side, run.position)
            try:
                stop.rearm(task, before, run.frame["time"])
            except ValueError:
                pass
            else:
                raise AssertionError("Old task accepted for rearm")
            fresh = supply_task(planner, before, run.frame["time"])
            try:
                stop.rearm(fresh, features(side, run.position, located=False), run.frame["time"])
            except ValueError:
                pass
            else:
                raise AssertionError("Invalid localization accepted for rearm")
            stop.rearm(fresh, before, run.frame["time"])
            parking = canonical_xy(*run.position, side)
            advance(parking, 15)
            assert observations[-1]["max_displacement_m"] < .03
            advance((5., 3.), 25)
            assert observations[-1]["max_displacement_m"] > .1
        return dict(side=side, variant=style, injected=failure, phases=observations,
                    events=[] if stop is None else stop.events,
                    stopped_goal_frames=sum(row["effective_goal"] is not None for row in failures),
                    backend_moving_ticks=sum(row["command_nonzero"] for row in failures))
    finally:
        run.match.close()


def load_hunter():
    path = HUNTER / "trace.jsonl.gz"
    result = json.loads((HUNTER / "result.json").read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest() == result["trace_sha256"]
    with gzip.open(path, "rt") as stream:
        return {round(row["time"], 1): row for row in map(json.loads, stream)}


def probe(config, start, goal, heading):
    side = "blue"
    run = NativeRun(config, side, start, heading=heading, seed=20172017)
    try:
        guard = Geometry(run.match.arena)
        planner = CrossPlanner(guard, side, config["lineup"]["7"])
        obs = features(side, run.position)
        task = IngressTask(planner, 0., obs, 1, goal)
        env = build_drive(config, side, planner, SimpleNamespace(task=task), use_ingress=True)
        drive = env.executor.module.drive
        physical_goal = canonical_xy(*goal, side)
        memory = {}
        trace = []
        for _ in range(100):
            robot, frame = run.robot, run.frame
            command = drive(robot, physical_goal, frame, memory, .08)
            next_frame = run.step(command)
            trace.append(dict(tick=frame["tick"], time=frame["time"],
                              position=list(canonical_xy(robot["x"], robot["y"], side)),
                              after=list(canonical_xy(*run.position, side)),
                              effective_goal=list(goal), move=list(command.get("move", (0., 0.))),
                              vx=robot["vx"], vy=robot["vy"], z=robot["z"],
                              heading=robot["heading"], tipped=robot["tipped"],
                              grounded=robot["grounded"], wheel_loads_n=robot["wheel_loads_n"],
                              events=next_frame["events"]))
        return dict(start=start, heading=heading, trace=trace,
                    nonzero_move_ticks=sum(math.hypot(*r["move"]) > .01 for r in trace),
                    collision_events=sum(e.get("type") == "collision"
                                         for r in trace for e in r["events"]),
                    displacement_m=math.dist(start, canonical_xy(*run.position, side)),
                    max_displacement_m=max(math.dist(start, r["after"]) for r in trace))
    finally:
        run.match.close()


def watchdog(config, side, at_supply):
    from rmuc_arena.engine import arena_map

    zone = next(z for z in arena_map("rmuc2027")["zones"] if z["id"] == "red_supply")
    start = (zone["x"], zone["y"]) if at_supply else (5., 3.)
    run = NativeRun(config, side, start)
    try:
        guard = Geometry(run.match.arena)
        planner = Planner(guard, side, config["lineup"]["7"])
        task = supply_task(planner, features(side, run.position), 0.)
        boundary = Boundary(config, task)

        def new_drive():
            return build_drive(config, side, planner, boundary).executor.module.drive

        motion = RecoveryMotion(boundary, guard, side, new_drive)
        active_commands = hold_violations = final_moving_ticks = 0
        for second in range(26):
            now = run.frame["time"]
            obs = features(side, run.position)
            task.update(obs, now)
            hold_violations += at_supply and task.phase != "hold"
            proposed = canonical_xy(*run.position, side) if at_supply else (8., 3.)
            motion.prepare(obs, proposed, now)
            for _ in range(20):
                command = motion.command(run.robot, run.frame)
                moving = math.hypot(*command["move"]) > .01
                active_commands += moving
                final_moving_ticks += second >= 21 and moving
                if motion.stop_reason is not None:
                    assert command == {"move": (0., 0.)}
                # Simulate an actuator with zero displacement before failure.
                # The cancellation dispatch itself goes through the backend.
                if not at_supply and motion.stop_reason is None:
                    command = {"move": (0., 0.)}
                motion.acknowledge_step(run.step(command))
        if at_supply:
            # The existing boundary may first center the chassis in the supply zone.
            assert not hold_violations and not motion.events and final_moving_ticks == 0, (
                side, task.audit(), motion.events, hold_violations, final_moving_ticks,
            )
        else:
            assert task.failure == "no_net_progress" and active_commands > 0
            stop, ack = motion.events
            assert stop["event"] == "stop_requested" and math.isclose(stop["time"], 24.)
            assert ack["event"] == "stop_acknowledged" and math.isclose(ack["time"], 24.05)
        return dict(side=side, at_supply=at_supply, phase=task.phase, failure=task.failure,
                    requested_moving_ticks=active_commands, final_moving_ticks=final_moving_ticks,
                    events=motion.events)
    finally:
        run.match.close()


def archive_comparison():
    groups = {}
    for root, label in [
        ("engineering_fresh_v1", "conditional"), ("engineering_fresh_v1", "resources_return"),
        ("engineering_fresh_v1", "new_recovery"), ("staged_full_v3", "cross"),
    ]:
        folder = ROOT / "rm_runs" / f"radar27_adaptive_cross7_{root}" / "games" / label
        paths = sorted(folder.glob("*/trace.jsonl.gz"))
        assert len(paths) == 6
        if label == "new_recovery":
            for path in paths:
                result = json.loads(path.with_name("result.json").read_text())
                assert hashlib.sha256(path.read_bytes()).hexdigest() == result["trace_sha256"]
            groups[label] = dict(games=len(paths), failed_owner_samples=None,
                                 reason="legacy decision owner/phase unavailable")
            continue
        reports = [audit_game(path) for path in paths]
        segments = [segment for row in reports for segment in row["recovery_segments"]
                    if segment["phase"] == "failed" and segment["source"] == "recovery_network"
                    and segment["alive_at_sample"]]
        groups[label] = dict(games=len(paths), failed_owner_samples=sum(s["samples"] for s in segments),
                             reports=reports)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    config = json.loads(CONFIG.read_text())
    setup(config)
    matrix = [exercise(config, side, style, "task_failed")
              for side in ("red", "blue")
              for style in ("conditional", "resources_return", "candidate")]
    matrix += [exercise(config, side, "candidate", fault)
               for side in ("red", "blue") for fault in ("missing_localization", "inactive")]
    (out / "paired.json").write_text(json.dumps(matrix, indent=2) + "\n")
    for row in matrix:
        print(row["side"], row["variant"], row["injected"],
              f"retained_goal={row['stopped_goal_frames']} moving_ticks={row['backend_moving_ticks']}")
    watchdog_cases = [watchdog(config, side, at_supply) for side in ("red", "blue")
                      for at_supply in (False, True)]
    (out / "watchdog.json").write_text(json.dumps(watchdog_cases, indent=2) + "\n")
    for row in watchdog_cases:
        print(row["side"], "watchdog", row["phase"], row["events"])
    (out / "archive_comparison.json").write_text(json.dumps(archive_comparison(), indent=2) + "\n")
    archived = load_hunter()
    recorded = []
    for timestamp in (165.3, 170.3):
        start = archived[timestamp]["position"]
        goal = archived[round(timestamp + 1, 1)]["goal"]
        for heading in (0., math.pi/2, math.pi, -math.pi/2):
            row = probe(config, start, goal, heading)
            row["archived_start_sample_s"] = timestamp
            recorded.append(row)
            print(f"Hunter sample {timestamp} heading {heading:+.2f} "
                  f"nonzero={row['nonzero_move_ticks']}/100 max displacement={row['max_displacement_m']:.3f}m")
    (out / "native_probe.json").write_text(json.dumps(recorded, indent=2) + "\n")
    source_files = [CONFIG, Path(__file__), Path(config["baseline"]),
                    ROOT / "rm_rl/recovery_motion_stop.py",
                    Path(config["app"]) / "simulation/target/release/rmuc-sim"]
    receipt = dict(paired_cases=len(matrix), watchdog_cases=len(watchdog_cases),
                   physical_probes=len(recorded), full_matches=0, training_updates=0,
                   sha256={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in source_files})
    (out / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
