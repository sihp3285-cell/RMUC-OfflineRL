"""Freeze a suite before evaluating any navigation method."""
import gzip
import hashlib
import json
import math
from pathlib import Path
import random

from rm_rl.continuous_recovery.env import distance
from scripts.arena import validate_recovery_motion as motion

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "rm_runs"
WIDTH = RUNS / "radar_recovery_width_20261123"
ARCHIVE = RUNS / "station_transfer_audit_20261212_v2/summary.json"
ARMS = ("direct", "ppo8192", "wide256", "route", "hybrid")
BANDS = {"near": (.7, 4.), "mid": (4., 9.), "far": (9., 15.)}
SPLITS = {"train": 16, "dev": 4, "holdout": 6}
HORIZON = 60
FEATURES = ("x", "y", "dx", "dy", "distance", "safe_start", "direct_path", "route_found",
            "route_length", "first_dx", "first_dy", "height", "prior_goal")


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + "\n")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def band(d):
    return "near" if d < 4 else "mid" if d < 9 else "far"


def historical(zone):
    record = read(ARCHIVE)
    for group in ("stability", "radar27_recovery_supervisor7_v1", "radar27_recovery_fullprobe7_v1"):
        for e in record[group]["entries"]:
            path = RUNS / e["game"]
            receipt = read(path.with_name("result.json"))
            if sha(path) != receipt["trace_sha256"]:
                raise ValueError(f"Changed trace {path}")
            with gzip.open(path) as f:
                rows = list(map(json.loads, f))
            i = next(j for j, r in enumerate(rows) if r["decision"]["time"] == e["t"])
            prev, now = rows[i-1], rows[i]["decision"]
            if not i or prev["time"] != e["t"] or now["supervision"]["action_source"] != "recovery_network":
                raise ValueError("Cannot align decision")
            received = [prev["received_fields"]["ally.7." + k]["value"] for k in ("x", "y")]
            d = distance(received, zone)
            if abs(d - e["distance_m"]) > 1e-5:
                raise ValueError("Different distance convention")
            xy = prev["position"]
            heading = None
            for old in reversed(rows[max(0, i-5):i-1]):
                p = old["position"]
                if math.dist(xy, p) > .05:
                    heading = math.atan2(xy[1]-p[1], xy[0]-p[0])
                    break
            yield dict(split="history", group=band(d), side=receipt["job"]["side"], xy=xy,
                       heading=heading, received=received, source=e, trace_sha256=receipt["trace_sha256"],
                       last_goal=prev["goal"], last_raw=prev["raw_goal"],
                       original_route=now["task"]["route_available"], original_phase=now["task"]["phase"])


def make_cases(guard, planner, zone):
    cases = []
    for i, row in enumerate(historical(zone)):
        seed = 261214000 + i
        if row["heading"] is None:
            row["heading"] = random.Random(seed).uniform(-math.pi, math.pi)
        cases.append(dict(row, seed=seed, key=f"history-{i:02d}"))
    if len(cases) != 28:
        raise ValueError("Expected all 28 historical entries")
    for s, (split, count) in enumerate(SPLITS.items()):
        for j, (group, (lo, hi)) in enumerate(BANDS.items()):
            for i in range(count):
                seed = 261215000 + s*1000 + 100*j + i
                rng = random.Random(seed)
                for _ in range(5000):
                    xy = [rng.uniform(.65, 13.6), rng.uniform(.65, 14.35)]
                    if lo <= distance(xy, zone) < hi and guard.valid(xy) and planner.safe.valid(xy):
                        break
                else:
                    raise RuntimeError(f"No legal layout for {seed}")
                heading = rng.uniform(-math.pi, math.pi)
                sides = ("red", "blue") if split != "train" else (("red", "blue")[i % 2],)
                for side in sides:
                    cases.append(dict(split=split, group=group, seed=seed, key=f"{split}-{seed}-{side}",
                                      side=side, xy=xy, heading=heading, last_goal=None, last_raw=None))
    return cases


def weights(config):
    return {"ppo8192": Path(config["candidate_recovery"]), "wide256": WIDTH / "tuned256.pt"}


def manifest(config):
    models = weights(config)
    frozen = read(RUNS / "sentryweave_paired_arena_20261124/manifest.json")["hashes"]
    if (sha(models["ppo8192"]) != frozen[str(models["ppo8192"])]
            or sha(models["wide256"]) != read(WIDTH / "training.json")["tuned256"]["sha256"]):
        raise ValueError("Checkpoint mismatch")
    app = Path(config["app"])
    paths = [Path(__file__), Path(__file__).with_name("collect.py"), motion.CONFIG, ARCHIVE,
             Path(config["baseline"]), *models.values(), app / "config/rules.json",
             app / "simulation/target/release/rmuc-sim", ROOT / "docs/STATION_BRANCH_PLAN_20261212.md",
             *sorted((app / "rmuc_arena").glob("*.py")), *sorted((ROOT / "rm_rl").rglob("*.py"))]
    paths.extend(ROOT / "scripts/arena" / name for name in
                 ("validate_recovery_motion.py", "compare_recovery_stop_full.py"))
    return {str(path): sha(path) for path in paths}
