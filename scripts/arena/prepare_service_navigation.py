"""Teacher qualification for an unarmed station visit, dwell and exit."""
import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from rm_rl.continuous_recovery.env import contains
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.goal_contract7.boundary import Boundary
from rm_rl.recovery_motion_stop import RecoveryMotion
from rm_rl.specialist7.tasks import interior_goal
from rm_rl.waypoint.protocol27_sim import ProtocolAdapter
from rm_rl.waypoint.radar import RadarConfig, canonical_xy
from scripts.arena.validate_recovery_motion import (
    CONFIG, ROOT, Geometry, NativeRun, Planner, build_drive, setup,
)

PILOT_CONFIG = ROOT / "configs/radar/service_navigation_pilot_20261118.json"


def run_case(config, parameters, layout, side, output, selector=None, full_duration=None,
             retry=None):
    heading = layout.get("heading", math.pi / 2) - (math.pi if side == "blue" else 0.)
    native = NativeRun(config, side, layout["start"], heading=heading, seed=layout["seed"],
                       duration=full_duration or 60)
    try:
        guard = Geometry(native.match.arena)
        planner = Planner(guard, side, config["lineup"]["7"])
        station = next(zone for zone in guard.arena["zones"] if zone["id"] == "red_supply")
        service = interior_goal(np.asarray(layout["start"]), station, planner.safe)
        exit_goal = np.asarray(layout["exit"], dtype=np.float32)
        sensor = ProtocolAdapter(RadarConfig(**config["sensor"]), side, layout["seed"] + 193)
        observed = sensor.observe(native.frame)
        for _ in range(60):
            if localization(observed) is not None:
                break
            observed = sensor.observe(native.step({"move": (0., 0.)}))
        if localization(observed) is None:
            raise RuntimeError("No received localization during startup")

        start = native.frame["time"]
        task = SimpleNamespace(kind="service", phase="approach", failure=None,
                               planner=planner, inside=False, goal=service, last_progress=start)
        boundary = Boundary(config, task)
        move = RecoveryMotion(boundary, guard, side,
                              lambda: build_drive(config, side, planner, boundary).executor.module.drive)
        best = float("inf")
        last_position = localization(observed)
        confirmed_inside_since = None
        confirmed_exit_since = None
        first_seen_in_zone = None
        departure_s = None
        contact_s = longest_contact_s = 0.
        recorded = []
        physical_count = 0
        physical_exit = False
        zone_id = side + "_supply"
        for _ in range(parameters["timeout_s"] + 1):
            now = native.frame["time"]
            location = localization(observed)
            if location is not None:
                if task.phase in ("approach", "dwell"):
                    task.inside = contains(location, station)
                    close = task.inside and math.dist(location, service) <= parameters["arrival_radius_m"]
                    if close:
                        if confirmed_inside_since is None:
                            confirmed_inside_since = now
                            if first_seen_in_zone is None:
                                first_seen_in_zone = now - start
                        task.phase = "dwell"
                        if now - confirmed_inside_since >= parameters["dwell_s"]:
                            task.phase = "exit"
                            task.goal = exit_goal
                            task.last_progress = now
                            best = float("inf")
                            departure_s = now - start
                    else:
                        task.phase = "approach"
                        confirmed_inside_since = None
                offset = math.dist(location, task.goal)
                if offset + .15 < best:
                    best, task.last_progress = offset, now
                # A valid detour can briefly move away from the final destination.
                if math.dist(last_position, location) >= .20:
                    last_position, task.last_progress = location, now
                if task.phase == "exit":
                    if not contains(location, station) and offset <= parameters["arrival_radius_m"]:
                        if confirmed_exit_since is None:
                            confirmed_exit_since = now
                        elif now - confirmed_exit_since >= 1.:
                            task.phase = "complete"
                            end = canonical_xy(*native.position, side)
                            physical_exit = (not contains(end, station)
                                             and math.dist(end, exit_goal)
                                             <= parameters["arrival_radius_m"])
                            break
                    else:
                        confirmed_exit_since = None
                if (task.phase != "dwell"
                    and now - task.last_progress >= parameters["stall_timeout_s"]):
                    task.phase, task.failure = "failed", "no_progress"
            if now - start >= parameters["timeout_s"]:
                task.phase, task.failure = "failed", "timeout"

            proposal, from_model = task.goal, False
            if (selector is not None and location is not None
                and task.phase in ("approach", "exit") and offset > .55):
                proposal, from_model = selector(location, task.goal, task.phase, planner)
            elif selector is not None and hasattr(selector, "reset"):
                selector.reset()
            pause = False
            if retry is not None:
                moving_phase = task.phase in ("approach", "exit")
                if moving_phase and location is not None:
                    pause = retry.update(location, task.goal, task.phase, planner, now)
                else:
                    retry.reset()
            effective = move.prepare(observed, proposal, now)
            if pause and move.stop_reason is None:
                move._clear_target()
                move.drive = move.new_drive()
                effective = None
            record = dict(time=now, phase=task.phase,
                          received_xy=None if location is None else location.tolist(),
                          task_goal=task.goal.tolist(), requested=proposal.tolist(),
                          model_proposal=from_model,
                          replan_pause=pause and move.stop_reason is None,
                          effective=None if effective is None else effective.tolist(),
                          position=canonical_xy(*native.position, side))
            recorded.append(record)
            for _ in range(1 if move.stop_reason else 20):
                frame = native.step(move.command(native.robot, native.frame))
                move.acknowledge_step(frame)
                physical_count += 1
                contacts = native.robot["zone_contacts"]
                contact = contacts.get(zone_id, 0.) > 0 and contains(
                    canonical_xy(*native.position, side), station)
                contact_s = contact_s + .05 if contact else 0.
                longest_contact_s = max(longest_contact_s, contact_s)
                observed = sensor.observe(frame)
            if move.stop_reason:
                break

        completed = (task.phase == "complete" and physical_exit
                     and longest_contact_s + 1e-8 >= parameters["dwell_s"])
        trace_file = output / f"{layout['id']}-{side}.jsonl.gz"
        with gzip.open(trace_file, "wt") as trace:
            for row in recorded:
                trace.write(json.dumps(row, allow_nan=False) + "\n")
        elapsed = round(native.frame["time"] - start, 2)
        finish_time = None
        if full_duration is not None:
            while native.frame["status"] != "finished":
                native.step({"move": (0., 0.)})
            finish_time = native.frame["time"]
            assert math.isclose(finish_time, full_duration)
        return dict(layout=layout["id"], seed=layout["seed"], side=side, required=layout["required"],
                    completed=completed, phase=task.phase, stop_reason=move.stop_reason,
                    elapsed_s=elapsed, full_duration_s=finish_time,
                    first_confirmed_station_s=first_seen_in_zone, departure_s=departure_s,
                    native_dwell_s=round(longest_contact_s, 2), native_exit=physical_exit,
                    native_end_contacts=native.robot["zone_contacts"],
                    final_error_m=math.dist(canonical_xy(*native.position, side), exit_goal),
                    model_selected_frames=sum(r["model_proposal"] for r in recorded),
                    replan_events=[] if retry is None else retry.events,
                    physical_steps=physical_count, events=move.events,
                    trace=trace_file.name, trace_sha256=hashlib.sha256(trace_file.read_bytes()).hexdigest())
    finally:
        native.match.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    config = json.loads(CONFIG.read_text())
    parameters = json.loads(PILOT_CONFIG.read_text())
    setup(config)
    rows = []
    for layout in parameters["layouts"]:
        for side in ("red", "blue"):
            result = run_case(config, parameters, layout, side, args.out)
            rows.append(result)
            (args.out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(layout["id"], side, result["completed"], result["phase"],
                  result["elapsed_s"], result["native_dwell_s"], result["stop_reason"], flush=True)
    required = [row for row in rows if row["required"]]
    paths = [Path(__file__), CONFIG, PILOT_CONFIG, Path(config["baseline"])]
    receipt = dict(schema=parameters["schema"], episodes=len(rows), shots=False,
                   training_updates=0, demonstration_split_used=False,
                   required_cases=len(required), required_passes=sum(r["completed"] for r in required),
                   teacher_qualified=all(r["completed"] for r in required),
                   hashes={str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (args.out / "complete.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
