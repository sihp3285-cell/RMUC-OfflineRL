"""Full-duration Arena movement-only comparison of recovery cancellation."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
import gzip
import json
import math
import multiprocessing as mp
from pathlib import Path

import numpy as np
import torch

from rm_rl.adaptive_cross7.support_v2 import Controller as Conditional
from rm_rl.continuous.env import sentry
from rm_rl.continuous_recovery.env import contains
from rm_rl.continuous_scratch.boundary import localization
from rm_rl.goal_contract7.navigation import Planner, install_executor
from rm_rl.goal_contract7.task import Task
from rm_rl.recovery_motion_stop import RecoveryMotion
from rm_rl.recovery_supervisor7.policy import Controller as Repair
from rm_rl.specialist7.env import Env
from rm_rl.waypoint.protocol27 import FIELD_INDEX, FIELDS
from rm_rl.waypoint.radar import canonical_xy

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/radar/adaptive_cross7_engineering_fresh_v1.json"
MOTION_FIELDS = frozenset({
    "move", "heading", "yaw_rate", "power", "brake", "altitude",
    "leg_height", "lean", "jump", "climb", "crouch",
})
FAULT_START = 150.
FAULT_END = 176.
REQUEST_END = 186.
REARM_AT = 189.


class MovementOnlyEnv(Env):
    def _commands(self):
        # The whitelist is applied to every unit of both teams, before dispatch.
        commands = {
            side: {slot: {field: value for field, value in action.items()
                          if field in MOTION_FIELDS}
                   for slot, action in actions.items()}
            for side, actions in self.raw_commands().items()
        }
        ours = commands[self.side]
        if self.replan_pause or self.inject_fault and FAULT_START <= self.frame["time"] < FAULT_END:
            ours["7"] = {"move": [0., 0.]}
        if self.motion is not None and self.motion.stop_reason is not None:
            tick = self.match.snapshot()["tick"]
            ours["7"] = self.motion.command(None, {"tick": tick})
            self.tick_counts["stop_ticks_issued"] += 1
        if math.hypot(*ours["7"].get("move", (0., 0.))[:2]) > .01:
            self.tick_counts["moving_control_batches"] += 1
            if self.failed_recovery:
                self.tick_counts["moving_control_batches_after_failed"] += 1
        return commands


def request_recovery(row, now, start=FAULT_START, end=REQUEST_END):
    # Change router input only. The Arena robot's physical HP is untouched.
    if start <= now < end:
        modified = dict(row, obs=row["obs"].copy())
        i = FIELD_INDEX["ally.7.hp"]
        modified["obs"][3*i:3*i+3] = (100. / FIELDS[i].scale, 1., 0.)
        return modified
    return row


def one(config, output, job, variant, inject_fault=True, record_physics=False,
        route_checkpoint=None, service_start=None, radar_audit=None):
    torch.set_num_threads(1)
    env = MovementOnlyEnv(config)
    env.motion = None
    env.inject_fault = inject_fault
    env.tick_counts = Counter()
    env.failed_recovery = False
    env.replan_pause = False
    policy = Repair(config, True, False) if variant == "resources_return" else Conditional(config, handoff=False)
    if radar_audit is not None:
        radar_audit.attach(policy, config)
    service_trial = route_checkpoint is not None or service_start is not None
    request_start = FAULT_START if service_start is None else service_start
    request_end = request_start + (REQUEST_END - FAULT_START)
    selector = None
    replan = None
    if variant == "service_replan":
        from scripts.arena.check_service_replan import ProgressRetry

        replan = ProgressRetry()
    if variant == "service_bc":
        from scripts.arena.train_service_route_v2 import SCHEMA, RouteSelector, model_v2

        saved = torch.load(route_checkpoint, map_location="cpu", weights_only=True)
        if saved["schema"] != SCHEMA:
            raise ValueError("Unexpected service checkpoint schema")
        model = model_v2(torch)
        model.load_state_dict(saved["model"])
        model.eval()

        def apply_model(features):
            with torch.inference_mode():
                return model(torch.from_numpy(features)).numpy()

        selector = RouteSelector(apply_model)
    key = f"{job['opponent']}-{job['seed']}-{job['side']}"
    directory = output / "games" / key / variant
    directory.mkdir(parents=True)
    try:
        row = env.reset(job["seed"], job["side"], "full", family="full",
                        opponent=job["opponent"], teammate=config["baseline"], horizon=420.)
        env.planner = Planner(env.guard, env.side, config["lineup"]["7"])
        supply = next(z for z in env.guard.arena["zones"] if z["id"] == "red_supply")
        env.execution_counts = Counter()
        original_drive = {side: executor.module.drive for side, executor in env.executors.items()}
        install_executor(env)
        native_step = env.match.step
        previous_frame = env.frame
        physics = None

        def observed_step(commands):
            nonlocal previous_frame
            result = native_step(commands)
            controlled = sentry(result, env.side)
            assert not result["projectiles"] and controlled["damage"] == 0
            if env.motion is not None and env.motion.stop_reason is not None:
                assert commands[env.side]["7"] == {"move": (0., 0.)}
                env.motion.acknowledge_step(result)
            if physics is not None:
                previous = sentry(previous_frame, env.side)
                impact = [e for e in result["events"] if e.get("type") == "collision"
                          and e.get("robot") == controlled["id"]]
                physics.write(json.dumps(dict(
                    time=result["time"], tick=result["tick"],
                    decision_s=now, mode=policy.mode,
                    goal=None if env.goal is None else list(map(float, env.goal)),
                    command=commands[env.side]["7"],
                    start=[previous["x"], previous["y"]],
                    end=[controlled["x"], controlled["y"]],
                    speed=math.hypot(controlled["vx"], controlled["vy"]),
                    heading=controlled["heading"], tipped=controlled["tipped"],
                    grounded=controlled["grounded"], incidents=impact,
                ), allow_nan=False) + "\n")
            previous_frame = result
            return result

        env.match.step = observed_step
        counts = Counter()
        events = []
        end_before_resume = None
        first_supply_at = None
        dwell_s = longest_dwell_s = 0.
        with ExitStack() as files:
            trace = files.enter_context(gzip.open(directory / "trace.jsonl.gz", "wt", compresslevel=1))
            if record_physics:
                physics = files.enter_context(gzip.open(directory / "physics.jsonl.gz", "wt", compresslevel=1))
            while not row.get("done"):
                now = float(env.frame["time"])
                if env.replan_pause:
                    for side, executor in env.executors.items():
                        executor.module.drive = original_drive[side]
                    install_executor(env)
                    env.states[0] = None
                    env.replan_pause = False
                if (inject_fault and env.motion is not None and env.motion.stop_reason is not None
                    and end_before_resume is None and now >= REARM_AT):
                    reset_task = Task("recovery", env.planner, now)
                    if row["decision_active"]:
                        env.motion.rearm(reset_task, row["obs"], now)
                        policy.previous_mode = None
                        end_before_resume = now
                used = request_recovery(row, now, request_start, request_end) if inject_fault or service_trial else row
                goal = policy.predict(env, used)
                if radar_audit is not None:
                    radar_audit.record(now, used, policy, goal)
                task = policy.task
                failed = task is not None and task.kind == "recovery" and task.phase == "failed"
                if selector is not None:
                    location = localization(used["obs"])
                    if (location is not None and task is not None and task.kind == "recovery"
                        and task.phase == "transit" and task.goal is not None
                        and not policy.demand.ready and math.dist(location, task.goal) > .55):
                        goal, chosen = selector(location, task.goal, "approach", env.planner)
                        counts["model_goal_decisions"] += chosen
                    else:
                        selector.reset()
                if replan is not None:
                    location = localization(used["obs"])
                    if (row["decision_active"] and location is not None and task is not None
                        and task.kind == "recovery" and task.phase == "transit"
                        and task.goal is not None and request_start <= now < request_end
                        and math.dist(location, task.goal) > .55):
                        env.replan_pause = replan.update(location, task.goal, "approach", env.planner, now)
                    elif task is None or task.kind != "recovery":
                        replan.reset()
                env.failed_recovery = failed
                counts["failed_task_decisions"] += failed
                counts["pre_fault_decisions"] += now < FAULT_START
                if failed and not events:
                    events.append(dict(first_failed_s=now, reason=task.failure))
                if variant == "candidate" and failed and env.motion is None:
                    env.motion = RecoveryMotion(env.command, env.guard, env.side, lambda: None)
                stopping = env.motion is not None and (failed or env.motion.stop_reason is not None)
                if stopping:
                    env.motion.prepare(used["obs"], goal, now)
                if stopping or env.replan_pause:
                    boundary = env.command
                    if env.replan_pause:
                        boundary.filter.current = boundary.filter.pending = None
                        boundary.filter.since = boundary.filter.pending_since = 0.
                        boundary.raw = np.zeros(2, dtype=np.float32)
                        boundary.rejected = False
                        boundary.reject_since = None
                        boundary.last = dict(reason="route_replan")
                    boundary.last.update(raw_invalid=False, projected=False,
                                         unresolved=False, correction_m=0.)
                    boundary.apply = lambda *_: None
                    try:
                        row = env.step(goal)
                    finally:
                        del boundary.apply
                else:
                    row = env.step(goal)
                counts["failed_with_effective_goal"] += failed and env.goal is not None
                natural_window = not inject_fault or now < FAULT_START or now >= REARM_AT
                counts["normal_decisions_stopped"] += not failed and stopping and natural_window
                counts["recovery_decisions"] += policy.mode == "recovery"
                actual = sentry(env.frame, env.side)
                if service_trial and request_start <= now < request_end:
                    inside = contains(canonical_xy(actual["x"], actual["y"], env.side), supply)
                    if inside:
                        if first_supply_at is None:
                            first_supply_at = env.frame["time"]
                        dwell_s += env.frame["time"] - now
                        longest_dwell_s = max(longest_dwell_s, dwell_s)
                    else:
                        dwell_s = 0.
                trace.write(json.dumps(dict(
                    time=now, mode=policy.mode, failed=failed, stopped=stopping,
                    **({"replan_pause": True} if env.replan_pause else {}),
                    goal=None if env.goal is None else list(map(float, env.goal)),
                    position=[actual["x"], actual["y"]],
                )) + "\n")
                if env.steps % 60 == 0:
                    trace.flush()
                    if physics is not None:
                        physics.flush()
                    print(key, variant, f"{env.frame['time']:.1f}/420s", flush=True)
        assert row["terminated"] and math.isclose(env.frame["time"], 420.)
        result = dict(job=job, variant=variant, full_duration_s=env.frame["time"],
                      fault_injected=inject_fault, physics_recorded=record_physics,
                      counts=dict(counts), command_counts=dict(env.tick_counts), failures=events,
                      service_test=None if not service_trial else dict(first_supply_at=first_supply_at,
                          longest_sampled_dwell_s=longest_dwell_s, at_least_3s=longest_dwell_s >= 3.),
                      replan_events=[] if replan is None else replan.events,
                      stop_events=[] if env.motion is None else env.motion.events,
                      reset_decision_s=end_before_resume)
        (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        return result
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants", nargs="+",
                        choices=("conditional", "resources_return", "candidate", "service_bc", "service_replan"),
                        default=("conditional", "resources_return", "candidate"))
    parser.add_argument("--natural", action="store_true",
                        help="Use ordinary telemetry and movement, without a scheduled failure or reset")
    parser.add_argument("--record-physics", action="store_true")
    parser.add_argument("--service-checkpoint", type=Path)
    parser.add_argument("--service-start", type=float,
                        help="Start a 36-second diagnostic service request at this time")
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True)
    config = json.loads(CONFIG.read_text())
    jobs = [j for j in config["conditions"] if j["opponent"] == "gemini38_2027_hunter"]
    assert len(jobs) == 2 and {j["side"] for j in jobs} == {"red", "blue"}
    variants = args.variants
    if ("service_bc" in variants or args.service_checkpoint is not None) and (
        args.service_checkpoint is None or not args.natural or "candidate" in variants
    ):
        parser.error("Service comparison requires --natural and --service-checkpoint")
    if ("service_replan" in variants or args.service_start is not None) and (
        args.service_start is None or not args.natural or "candidate" in variants
        or not 0. <= args.service_start <= 380.
    ):
        parser.error("Replan comparison requires --natural and a valid --service-start")
    results = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as pool:
        pending = [pool.submit(one, config, output, job, variant, not args.natural,
                               args.record_physics, args.service_checkpoint, args.service_start)
                   for job in jobs for variant in variants]
        for future in as_completed(pending):
            result = future.result()
            results.append(result)
            print(json.dumps(result), flush=True)
    assert len(results) == len(jobs) * len(variants)
    fault = None if args.natural else dict(start_s=FAULT_START, removed_s=FAULT_END,
                                          request_end_s=REQUEST_END, rearm_at_s=REARM_AT)
    request_start = FAULT_START if args.service_start is None else args.service_start
    summary = dict(full_matches=len(results), full_duration_s=420., weapons_disabled=True, fault=fault,
                   service_request=None if args.service_checkpoint is None and args.service_start is None
                   else dict(start_s=request_start, end_s=request_start + REQUEST_END - FAULT_START,
                             synthetic_hp_input=True, motion_blocked=False),
                   results=results)
    (output / "complete.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
