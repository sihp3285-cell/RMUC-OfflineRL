"""Paired unarmed checks for a single navigation reset on lost route progress."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import math
import multiprocessing as mp
from pathlib import Path

from scripts.arena.prepare_service_navigation import CONFIG, PILOT_CONFIG, run_case, setup
from scripts.arena.train_service_navigation import dump, layout_for


class ProgressRetry:
    def __init__(self):
        self.events = []
        self.reset()

    def reset(self):
        self.phase = None
        self.best_remaining = math.inf
        self.last_progress = None
        self.used = False

    def update(self, location, goal, phase, planner, now):
        if phase != self.phase:
            self.reset()
            self.phase = phase
        if self.used:
            return False
        route = planner.route(location, goal)
        if route is None:
            # A reset is not a claim that an inaccessible endpoint is reachable.
            self.last_progress = None
            return False
        remaining = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
        if self.last_progress is None or remaining <= self.best_remaining - .30:
            self.last_progress = now
            self.best_remaining = remaining
            return False
        if now - self.last_progress < 8.:
            return False
        self.used = True
        self.events.append(dict(time=now, phase=phase, remaining_m=remaining,
                                best_remaining_m=self.best_remaining, cause="route_no_progress"))
        return True


def worker(config, params, layout, side, output, mode):
    setup(config)
    result = run_case(config, params, layout, side, output / mode,
                      retry=ProgressRetry() if mode == "reset_rule" else None)
    return dict(mode=mode, **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True)
    config, params = [json.loads(p.read_text()) for p in (CONFIG, PILOT_CONFIG)]
    # Preserve two known diagnostic layouts and add preselected unused seeds.
    choices = (("upper", 36118221), ("upper", 36118240), ("upper", 36118260),
               ("upper", 36118261), ("near", 36118262), ("far", 36118263))
    layouts = [layout_for(params, family, seed) for family, seed in choices]
    modes = ("direct_rule", "reset_rule")
    for mode in modes:
        (args.out / mode).mkdir()
    rows = []
    with ProcessPoolExecutor(max_workers=6, mp_context=mp.get_context("spawn")) as pool:
        pending = [pool.submit(worker, config, params, layout, side, args.out, mode)
                   for layout in layouts for side in ("red", "blue") for mode in modes]
        for future in as_completed(pending):
            result = future.result()
            rows.append(result)
            print(result["layout"], result["side"], result["mode"], result["completed"],
                  result["elapsed_s"], len(result["replan_events"]), flush=True)
            dump(args.out / "partial.json", rows)
    assert len(rows) == len(choices) * 4
    dump(args.out / "complete.json", dict(rows=rows, cases=len(rows), no_shooting=True,
         heldout_used=False, training_updates=0, known_seeds=[36118221, 36118240]))


if __name__ == "__main__":
    main()
